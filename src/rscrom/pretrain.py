"""Pretrain JMC-S1/2 on paired optical and SAR views."""

import argparse
from pathlib import Path

from rscrom.trainer.rscrom_trainer import RSCROMTrainer, TrainCfg

def parse_args() -> TrainCfg:
    parser = argparse.ArgumentParser(description=__doc__)

    # 数据 / IO
    parser.add_argument("--data-dir", required=True, help="Root of the extracted SEN1-2 dataset")
    parser.add_argument("--output-root", default="outputs", help="Directory for training artifacts")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="Experiment name (defaults to the script name)")

    # 模型
    parser.add_argument("--arch", type=str, default="jmc-small",
                        choices=["jmc-small", "jmc-base"])

    # 训练超参
    parser.add_argument("--batch-size-per-gpu", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--base-lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=-1,
                        help="Cap the number of warmup steps when positive")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--weight-decay-end", type=float, default=0.05)
    parser.add_argument("--mask-ratio", type=float, default=0.50)
    parser.add_argument("--optimizer", type=str, default="adamw",
                        choices=["adamw", "sgd", "lars"])
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "constant"])
    parser.add_argument("--use-fp16", action="store_true", default=False)

    # 保存 / 恢复
    parser.add_argument("--save-epochs", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=-1,
                        help="Cap the checkpoint interval in steps when positive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--pretrained-weights", type=str, default=None)

    # 调试
    parser.add_argument("--debug-max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--debug-max-epochs", type=int, default=None)

    args = parser.parse_args()

    # exp_name 默认取脚本文件名
    if args.exp_name is None:
        args.exp_name = Path(__file__).stem

    description = (
        f"RSCROM 预训练 ({args.arch})\n"
        f"Student: S2-RGB + S1-SAR → cross-modal masking recon\n"
        f"Teacher: S2-RGB → DINO cls token alignment\n"
        f"mask_ratio={args.mask_ratio}, lr={args.base_lr}, bs/gpu={args.batch_size_per_gpu}\n"
        f"dataset: SEN12"
    )

    cfg = TrainCfg(
        data_dir=args.data_dir,
        output_root=args.output_root,
        exp_name=args.exp_name,
        arch=args.arch,
        in_chans=[3, 1],
        batch_size_per_gpu=args.batch_size_per_gpu,
        epochs=args.epochs,
        base_lr=args.base_lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        warmup_steps=args.warmup_steps,
        save_epochs=args.save_epochs,
        save_steps=args.save_steps,
        weight_decay=args.weight_decay,
        weight_decay_end=args.weight_decay_end,
        mask_ratio=args.mask_ratio,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        use_fp16=args.use_fp16,
        seed=args.seed,
        resume=args.resume,
        pretrained_weights=args.pretrained_weights,
        debug_max_steps_per_epoch=args.debug_max_steps_per_epoch,
        debug_max_epochs=args.debug_max_epochs,
        recon_interval=500,
        description=description,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    trainer = RSCROMTrainer(cfg)
    trainer.run()
