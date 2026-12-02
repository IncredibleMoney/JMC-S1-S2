# Apache 2.0
import os
import sys
import math
import json
import time
import datetime
import logging
import contextlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Tuple

import torch
import torch.nn as nn

if hasattr(torch.backends, "cudnn"):
    import torch.backends.cudnn as cudnn  # type: ignore

from abc import ABC, abstractmethod

import jmc.utils as utils
from jmc.utils import DistEnv


# -----------------------------
# 1) 配置
# -----------------------------
@dataclass
class TrainCfg:
    # Model
    arch: str = "small"          # ["small", "base"]
    in_chans: int = 3
    mask_ratio: float = 0.75
    use_fp16: bool = False
    clip_grad: float = 3.0
    use_te: bool = False

    # Train/Optim
    batch_size_per_gpu: int = 128
    epochs: int = 200
    base_lr: float = 1e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    warmup_steps: int = -1
    weight_decay: float = 0.05
    weight_decay_end: float = 0.05
    optimizer: str = "adamw"     # ["adamw", "sgd", "lars"]
    scheduler: str = "cosine"    # ["cosine", "constant"]
    global_batch_ref: int = 256
    recon_interval: int = 5000
    find_unused_parameters: bool = False

    # Save checkpoint
    save_epochs: int = 20
    save_steps: int = -1

    # Data
    data_dir: str = "data/SEN12MS"
    num_workers: int = 8

    # Misc/IO
    output_root: str = "outputs"
    exp_name: str = "mae_with_te_exp"
    seed: int = 0
    resume: Optional[str] = None
    pretrained_weights: Optional[str] = None
    name: str = "mae"

    # Dist
    dist_url: str = "env://"

    # Others
    cudnn_benchmark: bool = True
    recon_subdir: str = "reconstruction_results"

    # Debug
    debug_max_steps_per_epoch: Optional[int] = None
    debug_max_epochs: Optional[int] = None

    # other hyper
    description: str = ""

    # log
    log_interval: int = 10


# -----------------------------
#  抽象基类：通用 Trainer
# -----------------------------
class BaseTrainer(ABC):
    """
    通用训练基类：
    - 负责 DistEnv、日志、模型封装、优化器/调度器、保存/恢复、主循环
    - 子类只需要实现：build_model / build_dataloader / forward_step
    - 可通过覆盖 _setup_* 钩子自定义初始化流程
    """

    def __init__(self, cfg: TrainCfg):
        self.cfg = cfg
        self.output_dir: Optional[str] = None
        self.env: Optional[DistEnv] = None
        self.device: Optional[torch.device] = None
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.lr_schedule = None
        self.wd_schedule = None
        self.fp16_scaler: Optional[torch.cuda.amp.GradScaler] = None
        self.train_loader = None
        self.train_sampler = None
        self.recon_dir: Optional[str] = None
        self.iters_per_epoch: int = 0
        self.train_start_time: Optional[float] = None
        self.total_train_iters: Optional[int] = None
        self.max_epochs: int = cfg.epochs
        self.log_interval = cfg.log_interval
        self.val_evaluator = None
        self.train_evaluator = None

    # -------- 抽象方法：由子类实现 --------
    @abstractmethod
    def build_model(self) -> nn.Module:
        pass

    @abstractmethod
    def build_dataloader(self) -> Tuple[Any, Any, Any]:
        pass

    @abstractmethod
    def build_val_dataloader(self) -> Tuple[Any, Any, Any]:
        pass

    @abstractmethod
    def forward_step(
        self,
        batch: Any,
        global_it: int,
        amp_ctx,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        pass

    @abstractmethod
    def validation(self, **kwargs):
        pass

    def extra_save_state(self) -> Dict[str, Any]:
        return {}

    def after_optimizer_step(self, global_it: int):
        pass

    # ====================================================================
    # setup() 拆分为可覆盖的子步骤
    # ====================================================================

    def setup(self):
        """主初始化入口，按顺序调用子步骤。子类覆盖对应 _setup_* 即可。"""
        self._setup_env()
        self._setup_data()
        self._setup_model()
        self._setup_optimizer()
        self._setup_amp()
        self._setup_extras()
        self._setup_resume()

    def _make_output_dir(self) -> str:
        """构造输出目录路径。子类可覆盖以自定义目录结构。"""
        current_time = utils.get_current_time(exact=False)
        exact_time = utils.get_current_time(exact=True)
        return os.path.join(self.cfg.output_root, current_time,
                            f"{self.cfg.exp_name}-{exact_time}")

    def _setup_env(self):
        """分布式环境、输出目录、日志"""
        cfg = self.cfg
        self.max_epochs = cfg.epochs
        self.log_interval = getattr(cfg, 'log_interval', 10)

        env = DistEnv(backend="nccl", dist_url=cfg.dist_url, seed=cfg.seed)
        env.setup()
        self.env = env
        self.device = env.device

        self.output_dir = self._make_output_dir()
        if cfg.resume is not None:
            self.output_dir = os.path.dirname(cfg.resume)

        if env.is_main_process:
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
            with open(os.path.join(self.output_dir, 'description.txt'), 'w') as f:
                f.write(cfg.description)
        utils.setup_logging(self.output_dir, env.is_main_process)

        if env.is_main_process:
            logging.info("git:\n  %s\n", utils.get_sha())
            logging.info("CFG:\n%s", json.dumps(asdict(cfg), indent=2, default=str))

        if hasattr(torch.backends, "cudnn") and cfg.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True

        logging.info(
            f"Device: {self.device}, rank={env.rank}, world_size={env.world_size}"
        )

    def _setup_data(self):
        """构建训练数据加载器"""
        dataset, self.train_loader, self.train_sampler = self.build_dataloader()
        if self.env.is_main_process:
            logging.info(f"Data loaded: {len(dataset)} samples.")

    def _setup_model(self):
        """构建模型、SyncBN、DDP 封装"""
        cfg = self.cfg
        model = self.build_model()
        model = model.to(self.device)
        if utils.has_batchnorms(model):
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        unused_flag = getattr(cfg, 'find_unused_parameters', False)
        model = self.env.wrap_model(model, find_unused_parameters=unused_flag)
        self.model = model

        model_without_ddp = self.env.unwrap_model(model)
        logging.info(f"Model parameters: {sum(p.numel() for p in model_without_ddp.parameters())}")

    def _setup_optimizer(self):
        """构建优化器及 LR/WD 调度器"""
        self.iters_per_epoch = len(self.train_loader)
        self.total_train_iters = self.max_epochs * self.iters_per_epoch
        self.optimizer, self.lr_schedule, self.wd_schedule = \
            self._build_optimizer_and_schedulers()
        if self.env.is_main_process:
            logging.info("Optimizer and schedulers ready.")

    def _setup_amp(self):
        """AMP GradScaler"""
        self.fp16_scaler = torch.cuda.amp.GradScaler(
            enabled=(self.cfg.use_fp16 and torch.cuda.is_available())
        )

    def _setup_resume(self):
        """从 checkpoint 恢复"""
        to_restore = {"epoch": 0}
        if self.cfg.resume:
            utils.restart_from_checkpoint(
                self.cfg.resume,
                run_variables=to_restore,
                model=self.env.unwrap_model(self.model),
                optimizer=self.optimizer,
                fp16_scaler=self.fp16_scaler,
                teacher=getattr(self, "teacher", None),
                dino_loss=getattr(self, "dino_loss", None),
            )
            if self.env.is_main_process:
                logging.info(
                    "Resumed from %s at epoch %d", self.cfg.resume, to_restore["epoch"]
                )
        self.start_epoch = to_restore["epoch"]

    def _setup_extras(self):
        """额外初始化（recon_dir 等）。子类可覆盖并调用 super()。"""
        recon_subdir = getattr(self.cfg, 'recon_subdir', None)
        if recon_subdir:
            self.recon_dir = os.path.join(self.output_dir, recon_subdir)
            if self.env.is_main_process:
                Path(self.recon_dir).mkdir(parents=True, exist_ok=True)

    # -------- Optimizer & Scheduler 构造 --------
    def _build_optimizer_and_schedulers(self):
        cfg = self.cfg
        model = self.env.unwrap_model(self.model)
        params_groups = utils.get_params_groups(model)
        for pg in params_groups:
            if "weight_decay" in pg:
                logging.info(f"Weight decay applied to group with {len(pg['params'])} params.")
            else:
                logging.info(f"No weight decay applied to group with {len(pg['params'])} params.")

        if cfg.optimizer == "adamw":
            optimizer = torch.optim.AdamW(params_groups, betas=(0.9, 0.95))
        elif cfg.optimizer == "sgd":
            optimizer = torch.optim.SGD(params_groups, lr=0.0, momentum=0.9)
        elif cfg.optimizer == "lars":
            optimizer = utils.LARS(params_groups)
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

        global_batch = cfg.batch_size_per_gpu * self.env.world_size
        max_lr = cfg.base_lr * (global_batch / cfg.global_batch_ref)
        logging.info(
            f"LR scaling: base_lr={cfg.base_lr:.6e}, "
            f"global_batch={global_batch}, ref={cfg.global_batch_ref} -> max_lr={max_lr:.6e}"
        )

        warmup_iters_from_epochs = cfg.warmup_epochs * self.iters_per_epoch
        if cfg.warmup_steps > 0:
            actual_warmup_iters = min(warmup_iters_from_epochs, cfg.warmup_steps)
        else:
            actual_warmup_iters = warmup_iters_from_epochs
        logging.info(
            f"Warmup: epochs={cfg.warmup_epochs}({warmup_iters_from_epochs} iters), "
            f"warmup_steps={cfg.warmup_steps}, actual={actual_warmup_iters}"
        )

        if cfg.scheduler == "cosine":
            lr_schedule = utils.cosine_scheduler(
                max_lr, cfg.min_lr, cfg.epochs,
                self.iters_per_epoch, warmup_iters=actual_warmup_iters,
            )
        elif cfg.scheduler == "constant":
            lr_schedule = utils.cosine_scheduler(
                max_lr, max_lr, cfg.epochs,
                self.iters_per_epoch, warmup_iters=actual_warmup_iters,
            )
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler}")

        wd_schedule = utils.cosine_scheduler(
            cfg.weight_decay, cfg.weight_decay_end,
            cfg.epochs, self.iters_per_epoch,
        )
        return optimizer, lr_schedule, wd_schedule

    # -------- 主训练入口 --------
    def run(self):
        self.setup()
        cfg = self.cfg
        env = self.env

        start_time = time.time()
        self.train_start_time = start_time
        if env.is_main_process:
            logging.info("Starting training!")

        max_epochs = cfg.epochs
        self.max_epochs = max_epochs
        if cfg.debug_max_epochs is not None:
            max_epochs = min(max_epochs, cfg.debug_max_epochs)
            logging.info(f"[DEBUG] Only run first {max_epochs} epochs.")

        save_interval_from_epochs = cfg.save_epochs * self.iters_per_epoch
        if cfg.save_steps > 0:
            self._save_interval_steps = min(save_interval_from_epochs, cfg.save_steps)
        else:
            self._save_interval_steps = save_interval_from_epochs
        self._last_save_step = 0
        logging.info(
            f"Save ckpt: save_epochs={cfg.save_epochs}({save_interval_from_epochs} steps), "
            f"save_steps={cfg.save_steps}, actual_interval={self._save_interval_steps} steps"
        )

        for epoch in range(self.start_epoch, max_epochs):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            stats = self.train_one_epoch(epoch)

            save_dict = {
                "model": env.unwrap_model(self.model).state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epoch": epoch + 1,
                "cfg": asdict(cfg),
            }
            if self.fp16_scaler is not None:
                save_dict["fp16_scaler"] = self.fp16_scaler.state_dict()
            extra_state = self.extra_save_state()
            save_dict.update(extra_state)

            current_step = (epoch + 1) * self.iters_per_epoch

            env.save_on_master(
                save_dict,
                os.path.join(self.output_dir, "last_ckpt.pth"),
            )

            if self._save_interval_steps > 0 and (current_step - self._last_save_step) >= self._save_interval_steps:
                env.save_on_master(
                    save_dict,
                    os.path.join(self.output_dir, f"ckpt_step{current_step}_epoch{epoch}.pth"),
                )
                self._last_save_step = current_step

            log_stats = {**{f"train_{k}": v for k, v in stats.items()}, "epoch": epoch}
            if env.is_main_process:
                with (Path(self.output_dir) / f"{cfg.name}_log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

        total_time = time.time() - start_time
        if env.is_main_process:
            logging.info(
                "Training time %s", str(datetime.timedelta(seconds=int(total_time)))
            )
        env.cleanup()

    # -------- 单个 epoch --------
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        if self.train_evaluator is not None:
            self.train_evaluator.reset()
        cfg = self.cfg
        env = self.env
        self.model.train()
        logging.info(f"Start training epoch {epoch}/{self.max_epochs}")
        epoch_avg_loss = 0.0
        epoch_avg_lr = 0.0
        epoch_avg_wd = 0.0
        actual_steps = 0

        use_amp = (self.fp16_scaler.is_enabled()) and torch.cuda.is_available()
        amp_ctx = (
            torch.cuda.amp.autocast(enabled=use_amp)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )

        for it, batch in enumerate(self.train_loader):
            if cfg.debug_max_steps_per_epoch is not None and it >= cfg.debug_max_steps_per_epoch:
                break

            global_it = len(self.train_loader) * epoch + it

            lr = float(self.lr_schedule[global_it])
            wd = float(self.wd_schedule[global_it])
            epoch_avg_lr += lr
            epoch_avg_wd += wd

            for i, pg in enumerate(self.optimizer.param_groups):
                pg["lr"] = lr
                if "weight_decay" in pg and pg["weight_decay"] > 0:
                    pg["weight_decay"] = wd

            loss, log_dict = self.forward_step(batch, global_it, amp_ctx)

            reduced_loss = env.all_reduce(loss.detach()).item()
            epoch_avg_loss += reduced_loss

            if not math.isfinite(reduced_loss):
                logging.critical("Loss is %s, stopping.", reduced_loss)
                sys.exit(1)

            self.optimizer.zero_grad(set_to_none=True)

            if self.fp16_scaler.is_enabled():
                self.fp16_scaler.scale(loss).backward()
                self.fp16_scaler.unscale_(self.optimizer)
            else:
                loss.backward()

            grad_norm = utils.get_gradients_norm(env.unwrap_model(self.model))
            if cfg.clip_grad:
                utils.clip_gradients(self.model, cfg.clip_grad)
            if self.fp16_scaler.is_enabled():
                self.fp16_scaler.step(self.optimizer)
                self.fp16_scaler.update()
            else:
                self.optimizer.step()

            self.after_optimizer_step(global_it)

            log_dict["grad_norm"] = grad_norm
            actual_steps += 1

            self._log_training(epoch, it, global_it, lr, wd, **log_dict)

        n = max(actual_steps, 1)
        epoch_avg_loss /= n
        epoch_avg_lr /= n
        epoch_avg_wd /= n
        if self.train_evaluator is not None:
            global_metrics = self.train_evaluator()
            global_metrics_reduced = {
                k: self.env.all_reduce(torch.tensor(v, device=self.device)).item()
                for k, v in global_metrics.items() if isinstance(v, (float, int))
            }
            if env.is_main_process:
                msg = " , ".join([f"{k}={v:.4f}" for k, v in global_metrics_reduced.items()])
                logging.info(
                    f"Averaged stats for epoch {epoch}: "
                    f"loss={epoch_avg_loss:.4f}, lr={epoch_avg_lr:.6f}, wd={epoch_avg_wd:.6f}"
                    + " , " + msg)
            return {"loss": epoch_avg_loss, "lr": epoch_avg_lr, "wd": epoch_avg_wd,
                    **global_metrics_reduced}

        if env.is_main_process:
            logging.info(
                f"Averaged stats for epoch {epoch}: "
                f"loss={epoch_avg_loss:.4f}, lr={epoch_avg_lr:.6f}, wd={epoch_avg_wd:.6f}"
            )

        return {"loss": epoch_avg_loss, "lr": epoch_avg_lr, "wd": epoch_avg_wd}

    def _log_training(self, epoch, cur_it, global_it, lr, wd, **log_dict):
        env = self.env
        if cur_it % self.log_interval == 0 and env.is_main_process:
            max_epochs = self.cfg.epochs
            msg = (f'Epoch: [{epoch}/{max_epochs}] | '
                   f'Iter: [{cur_it}/{self.iters_per_epoch}] | '
                   f'Global It: {global_it} | ')
            for k, v in log_dict.items():
                msg += f'{k}: {v:.4f} | '
            msg += f'lr: {lr:.6f} | wd: {wd:.6f}'

            if self.train_start_time is not None and self.total_train_iters:
                elapsed = time.time() - self.train_start_time
                done_iters = epoch * self.iters_per_epoch + cur_it + 1
                progress = max(min(done_iters / self.total_train_iters, 0.999999), 1e-6)
                est_total_sec = elapsed / progress
                remaining_sec = max(est_total_sec - elapsed, 0.0)
                elapsed_str = str(datetime.timedelta(seconds=int(elapsed)))
                eta_str = str(datetime.timedelta(seconds=int(remaining_sec)))
                msg += f' | elapsed: {elapsed_str} | eta: {eta_str}'

            logging.info(msg)
        return True
