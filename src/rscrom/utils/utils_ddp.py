# dist_env.py
import os
import random
from typing import Optional, Tuple
import logging
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

class DistEnv:
    """
    统一封装分布式训练环境，兼容 ROCm/DCU（底层 RCCL，用户侧依旧 backend='nccl'）。
    用法范例见文件末尾。
    """

    def __init__(
        self,
        backend: str = "nccl",
        dist_url: str = "env://",
        seed: int = 42,
        set_rocm_env: bool = True,
        use_barrier_on_init: bool = True,
    ):  
        self.logger = logging.getLogger(__name__)
        self.backend = backend
        self.dist_url = dist_url
        self.seed = seed
        self.set_rocm_env = set_rocm_env
        self.use_barrier_on_init = use_barrier_on_init
        self._initialized = dist.is_available() and dist.is_initialized()

    # ---------- 基础判断与环境 ----------
    @staticmethod
    def is_rocm_build() -> bool:
        return getattr(torch.version, "hip", None) is not None

    @staticmethod
    def _setup_rocm_env():
        # 只在 ROCm 构建时设置；若你在 NVIDIA 上，这些变量不会影响 CUDA。
        if not DistEnv.is_rocm_build():
            return
        os.environ.setdefault("NCCL_DEBUG", "WARN")
        os.environ.setdefault("HSA_FORCE_FINE_GRAIN_PCIE", "1")
        # 如遇到 P2P/IB 问题再开启：
        # os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        # os.environ.setdefault("NCCL_IB_DISABLE", "1")

    @property
    def local_rank(self) -> int:
        # 由 torchrun/slurm 注入
        return int(os.environ.get("LOCAL_RANK", "0"))

    @property
    def rank(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return int(os.environ.get("RANK", "0"))

    @property
    def world_size(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return int(os.environ.get("WORLD_SIZE", "1"))

    @property
    def is_main_node(self) -> bool:
        return self.rank == 0
    
    @property
    def is_main_process(self) -> bool:
        return self.is_main_node and self.local_rank == 0

    @property
    def device(self) -> torch.device:
        # ROCm 上依旧是 'cuda' 前缀；绑定到本地卡索引
        if torch.cuda.is_available():
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device("cpu")

    # ---------- 初始化与清理 ----------
    def setup_seed(self, seed: Optional[int] = None):
        s = self.seed if seed is None else seed
        random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def setup(self):
        """
        初始化进程组。建议用 torchrun 注入 RANK/WORLD_SIZE/LOCAL_RANK。
        """
        if self._initialized:
            return

        if self.set_rocm_env:
            self._setup_rocm_env()

        self.setup_seed()

        # 设备绑定要早于 init（每进程绑到本地那张卡）

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.logger.warning(f"Process rank {self.rank}/{self.world_size} using device cuda:{self.local_rank} ({torch.cuda.get_device_name(self.local_rank)})")
        else:
            self.logger.error(f"torch.cuda is not available. Process rank {self.rank}/{self.world_size} using CPU.")
        # 用 env:// 时可不显式传 rank/world_size，PyTorch 将从环境变量读取
        dist.init_process_group(backend=self.backend, init_method=self.dist_url)
        # 从环境变量中更新 
        self.dist_url = os.environ.get("MASTER_ADDR", "env://")

        if self.use_barrier_on_init:
            dist.barrier(device_ids=[self.local_rank] if torch.cuda.is_available() else None)

        self._initialized = True

    def cleanup(self):
        if dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        self._initialized = False

    def barrier(self):
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    # ---------- 日志与存档 ----------
    def print0(self, *args, **kwargs):
        if self.is_main_process:
            print(*args, **kwargs)
            self.logger.info(" ".join(str(a) for a in args))

    def save_on_master(self, state: dict, path: str):
        if not self.is_main_node:
            return
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        torch.save(state, path)
        self.logger.info(f"Saved checkpoint to {path}")

    # ---------- DDP 包装与 DataLoader ----------
    def wrap_model(self, model: torch.nn.Module, **ddp_kwargs) -> torch.nn.Module:
        """
        在已初始化的分布式环境下将模型包成 DDP；否则原样返回。
        默认不开启 broadcast_buffers 以减少同步开销。
        """
        model = model.to(self.device)
        if self.world_size > 1 and dist.is_initialized():
            ddp = DDP(
                model,
                device_ids=[self.local_rank] if torch.cuda.is_available() else None,
                output_device=self.local_rank if torch.cuda.is_available() else None,
                broadcast_buffers=False,
                **ddp_kwargs,
            )
            return ddp
        return model

    def unwrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        若模型是 DDP，则返回其 module 部分，否则原样返回。
        """
        if isinstance(model, DDP):
            return model.module
        return model

    def make_dataloader(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int,
        num_workers: int = 4,
        shuffle: bool = True,
        pin_memory: bool = True,
        drop_last: bool = False,
        persistent_workers: Optional[bool] = True,
        collate_fn=None,
    ) -> Tuple[DataLoader, Optional[DistributedSampler]]:
        """
        返回 (dataloader, sampler)。在分布式下自动使用 DistributedSampler。
        """
        sampler = None
        if self.world_size > 1 and dist.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
            effective_shuffle = False  # 有 sampler 时 DataLoader 不再 shuffle
        else:
            effective_shuffle = shuffle

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=effective_shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=bool(num_workers > 0 and persistent_workers),
            collate_fn=collate_fn,
        )
        return loader, sampler

    # ---------- 常用规约 ----------
    def all_reduce(self, tensor: torch.Tensor,op:str='mean') -> torch.Tensor:
        """
        对标量/张量做 all_reduce 求均值，返回新的张量。
        """
        t = tensor.detach().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            if op=='mean':
                t /= self.world_size
        return t

    def reduce_sum_float(self, value: float) -> float:
        """
        常用的 float 求和规约（例如样本数、正确数）。
        """
        t = torch.tensor([value], dtype=torch.float64, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item())


# ------------------ 用法示例 ------------------
# from dist_env import DistEnv
# def main():
#     env = DistEnv(backend="nccl", dist_url="env://", seed=42)
#     env.setup()
#
#     device = env.device
#     env.print0(f"Rank {env.rank}/{env.world_size} on {device}")
#
#     # 构建模型并包成 DDP
#     model = YourModel().to(device)
#     model = env.wrap_model(model)  # 分布式自动变成 DDP，单机返回原模型
#
#     # 构建 DataLoader
#     train_loader, train_sampler = env.make_dataloader(train_dataset, batch_size=128)
#     # 每个 epoch 前，若使用了 DistributedSampler，记得设置 epoch
#     # if train_sampler is not None:
#     #     train_sampler.set_epoch(epoch)
#
#     # 训练循环...
#     # 只在主进程存断点
#     # env.save_on_master({"model": model.module.state_dict() if isinstance(model, DDP) else model.state_dict()}, "ckpt.pt")
#
#     env.cleanup()
#
# if __name__ == "__main__":
#     main()
