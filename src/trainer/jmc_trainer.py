import os
import logging
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import jmc.utils as utils
from .base_trainer import BaseTrainer, TrainCfg as _BaseTrainCfg
from jmc.models.jmc import DINOLoss, jmc_vit_small, jmc_vit_base
from jmc.datasets.sen12_dataset import SEN12DatasetNN
from jmc.datasets.sen12ms_dataset import SEN12MSDatasetNN


@dataclass
class TrainCfg(_BaseTrainCfg):
    in_chans: int | list[int] | tuple[int, int] = (3, 2)
    dataset: str = "sen12ms"
    teacher_input: str = "rgb"
    tokenizer_layernorm: bool = True
    # DINO loss
    dino_out_dim: int = 4096
    teacher_temp: float = 0.04
    warmup_teacher_temp: float = 0.04
    warmup_teacher_temp_epochs: int = 0
    student_temp: float = 0.1

    # JMC-specific overrides
    batch_size_per_gpu: int = 256
    epochs: int = 100
    warmup_epochs: int = 20
    save_epochs: int = 5
    momentum_teacher: float = 0.996

    # HR branch
    use_hr_branch: bool = False
    hr_in_chans: int = 3
    hr_dino_weight: float = 1.0

    description: str = "JMC Trainer Config :\n"


class JMCTrainer(BaseTrainer):
    """Student-Teacher + DINO + EMA 预训练 Trainer"""

    # ------------------------------------------------------------------
    # build_model / build_dataloader：子类照常覆盖
    # ------------------------------------------------------------------

    def build_model(self) -> nn.Module:
        cfg = self.cfg
        model_kwargs = dict(use_hr_branch=cfg.use_hr_branch, hr_in_chans=cfg.hr_in_chans,
                            tokenizer_layernorm=cfg.tokenizer_layernorm)

        if cfg.arch in ("jmc-small", "jmc_small"):
            student = jmc_vit_small(mode='student', in_chans=cfg.in_chans, norm_pix_loss=True, **model_kwargs)
            teacher = jmc_vit_small(mode='teacher', in_chans=cfg.in_chans, **model_kwargs)
            logging.info("build jmc_vit_small model (use_hr_branch=%s)", cfg.use_hr_branch)
        elif cfg.arch in ("jmc-base", "jmc_base"):
            student = jmc_vit_base(mode='student', in_chans=cfg.in_chans, norm_pix_loss=True, **model_kwargs)
            teacher = jmc_vit_base(mode='teacher', in_chans=cfg.in_chans, **model_kwargs)
            logging.info("build jmc_vit_base model (use_hr_branch=%s)", cfg.use_hr_branch)
        else:
            raise NotImplementedError(f"Architecture {cfg.arch} is not supported.")

        if cfg.pretrained_weights:
            msg = utils.load_weights(student, cfg.pretrained_weights, checkpoint_key=("model", "student"))
            logging.info(f"Loaded pretrained weights from {cfg.pretrained_weights} with msg: {msg}")

        return student, teacher

    def build_dataloader(self):
        cfg = self.cfg
        env = self.env
        dataset_cls = SEN12MSDatasetNN if cfg.dataset == "sen12ms" else SEN12DatasetNN
        dataset = dataset_cls(base_dir=cfg.data_dir, num_views=2)
        train_loader, train_sampler = env.make_dataloader(
            dataset=dataset,
            batch_size=cfg.batch_size_per_gpu,
            num_workers=cfg.num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=None,
        )
        return dataset, train_loader, train_sampler

    def build_val_dataloader(self):
        return super().build_val_dataloader()

    def validation(self, **kwargs):
        return super().validation(**kwargs)

    # ------------------------------------------------------------------
    # _setup_* 钩子：只覆盖与基类不同的部分
    # ------------------------------------------------------------------

    def _setup_model(self):
        """Student + Teacher：DDP student, 冻结 teacher, 构建 EMA 参数对"""
        cfg = self.cfg
        env = self.env

        student, teacher = self.build_model()
        student.to(env.device)
        teacher.to(env.device)

        if utils.has_batchnorms(student):
            student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
            teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        unused_flag = getattr(cfg, 'find_unused_parameters', False)
        student = env.wrap_model(student, find_unused_parameters=unused_flag)
        student_without_ddp = env.unwrap_model(student)

        teacher.load_state_dict(student_without_ddp.state_dict(), strict=False)
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

        self.model = student
        self.teacher = teacher

        teacher_params = dict(teacher.named_parameters())
        self._ema_pairs = [
            (param_q, teacher_params[name])
            for name, param_q in student_without_ddp.named_parameters()
            if name in teacher_params
        ]

        logging.info(f"Student parameters: {sum(p.numel() for p in student_without_ddp.parameters())}")
        logging.info(f"Trainable parameters: {sum(p.numel() for p in student_without_ddp.parameters() if p.requires_grad)}")
        logging.info(f"Teacher parameters: {sum(p.numel() for p in teacher.parameters())}")

    def _setup_optimizer(self):
        """基类优化器 + momentum schedule"""
        super()._setup_optimizer()
        cfg = self.cfg
        self.momentum_schedule = utils.cosine_scheduler(
            cfg.momentum_teacher, 1,
            self.max_epochs,
            self.iters_per_epoch,
        )

    def _setup_extras(self):
        """recon_dir + DINO loss"""
        super()._setup_extras()
        cfg = self.cfg
        self.dino_loss = DINOLoss(
            out_dim=cfg.dino_out_dim,
            warmup_teacher_temp=cfg.warmup_teacher_temp,
            teacher_temp=cfg.teacher_temp,
            student_temp=cfg.student_temp,
            warmup_teacher_temp_epochs=cfg.warmup_teacher_temp_epochs,
            nepochs=self.max_epochs,
        ).to(self.env.device)

    # ------------------------------------------------------------------
    # forward_step / after_optimizer_step / extra_save_state
    # ------------------------------------------------------------------

    def forward_step(
        self,
        batch: Any,
        global_it: int,
        amp_ctx,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = self.cfg
        device = self.device
        env = self.env
        if isinstance(batch, (list, tuple)):
            sars, opts, sars_target = batch[0], batch[1], batch[2]
            hrs = batch[4] if len(batch) > 4 and cfg.use_hr_branch else None
        else:
            raise RuntimeError("Unexpected SEN12MS or SEN1-2 batch format")

        opts = [im.to(device, non_blocking=True) for im in opts]
        sars = [im.to(device, non_blocking=True) for im in sars]
        sars_target = [im.to(device, non_blocking=True) for im in sars_target]
        if hrs is not None:
            hrs = [im.to(device, non_blocking=True) for im in hrs]

        with amp_ctx:
            teacher_sars = None if cfg.teacher_input == "rgb" else sars
            teacher_outputs = self.teacher(
                opts, teacher_sars, imgs_hr=hrs, concat_modalities=cfg.teacher_input == "concat",
            )
            teacher_targets = teacher_outputs['opt_latent_cls']
            if cfg.teacher_input == "separate":
                teacher_targets = torch.cat((teacher_targets, teacher_outputs['sar_latent_cls']), dim=0)

            if global_it % cfg.recon_interval == 0:
                student_outputs, recon_loss, recon_outputs = self.model(
                    opts, sars, imgs2_t=sars_target, imgs_hr=hrs,
                    mask_ratio=cfg.mask_ratio, return_output=True)
                if env.is_main_process:
                    utils.save_img_from_list2(
                        opts, sars, recon_outputs,
                        save_path=os.path.join(self.recon_dir, f"{global_it:05}.png"),
                        batch_index=-1, normalize=True)
            else:
                student_outputs, recon_loss = self.model(
                    opts, sars, imgs2_t=sars_target, imgs_hr=hrs,
                    mask_ratio=cfg.mask_ratio, return_output=False)

            student_outputs = student_outputs['latent_cls']

        cur_e = global_it // self.iters_per_epoch
        cls_dino_loss = self.dino_loss(student_outputs, teacher_targets, cur_e)

        hr_dino_loss_val = 0.0
        if cfg.use_hr_branch and hrs is not None:
            hr_teacher_outputs = teacher_outputs['hr_latent_cls']
            if hr_teacher_outputs is not None:
                hr_dino_loss = self.dino_loss(student_outputs, hr_teacher_outputs, cur_e)
                hr_dino_loss_val = hr_dino_loss
                cls_dino_loss = cls_dino_loss + cfg.hr_dino_weight * hr_dino_loss

        opt_recon_loss = recon_loss['opt_recon_loss']
        sar_recon_loss = recon_loss['sar_recon_loss']
        loss = opt_recon_loss + sar_recon_loss + cls_dino_loss

        hr_recon_loss_val = recon_loss.get('hr_recon_loss')
        if hr_recon_loss_val is not None:
            loss = loss + hr_recon_loss_val

        reduced_opt_loss = env.all_reduce(opt_recon_loss.detach()).item()
        reduced_sar_loss = env.all_reduce(sar_recon_loss.detach()).item()
        reduced_cls_loss = env.all_reduce(cls_dino_loss.detach()).item()
        log_dict = {
            'cls_dino_loss': reduced_cls_loss,
            "opt_recon_loss": reduced_opt_loss,
            "sar_recon_loss": reduced_sar_loss,
            'total_loss': reduced_opt_loss + reduced_sar_loss + reduced_cls_loss,
        }
        if hr_recon_loss_val is not None:
            reduced_hr_recon = env.all_reduce(hr_recon_loss_val.detach()).item()
            log_dict['hr_recon_loss'] = reduced_hr_recon
            log_dict['total_loss'] += reduced_hr_recon
        if cfg.use_hr_branch and hrs is not None and isinstance(hr_dino_loss_val, torch.Tensor):
            log_dict['hr_dino_loss'] = env.all_reduce(hr_dino_loss_val.detach()).item()

        return loss, log_dict

    def after_optimizer_step(self, global_it: int):
        m = self.momentum_schedule[global_it]
        with torch.no_grad():
            for param_q, param_k in self._ema_pairs:
                param_k.data.mul_(m).add_((1 - m) * param_q.data)

    def extra_save_state(self):
        return {
            'teacher': self.teacher.state_dict(),
            'dino_loss': self.dino_loss.state_dict(),
        }
