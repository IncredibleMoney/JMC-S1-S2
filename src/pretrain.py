"""Pretrain JMC-S1/2, MAE, or MultiMAE on SEN12MS."""

import argparse

from jmc.trainer.baseline_trainer import BaselineTrainer
from jmc.trainer.jmc_trainer import JMCTrainer, TrainCfg

def parse_args() -> TrainCfg:
    parser = argparse.ArgumentParser(description=__doc__)

    # 数据 / IO
    parser.add_argument("--data-dir", required=True, help="Root of the SEN12MS dataset")
    parser.add_argument("--dataset", choices=["sen12ms", "sen1-2"], default="sen12ms",
                        help="SEN12MS is the paper dataset; SEN1-2 is a legacy JMC recipe")
    parser.add_argument("--output-root", default="outputs", help="Directory for training artifacts")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="Experiment name (defaults to the architecture)")

    # 模型
    parser.add_argument("--arch", type=str, default="jmc-small",
                        choices=["jmc-small", "jmc-base", "mae-small", "mae-base",
                                 "multimae-small", "multimae-base"])
    parser.add_argument("--teacher-input", choices=["rgb", "concat", "separate"], default="rgb")
    parser.add_argument("--no-tokenizer-layernorm", action="store_true")

    # 训练超参
    parser.add_argument("--batch-size-per-gpu", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--base-lr", type=float, default=1.5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--warmup-steps", type=int, default=-1,
                        help="Cap the number of warmup steps when positive")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--weight-decay-end", type=float, default=0.05)
    parser.add_argument("--mask-ratio", type=float)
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

    is_jmc = args.arch.startswith("jmc")
    is_mae = args.arch.startswith("mae")
    if args.dataset == "sen1-2" and not is_jmc:
        parser.error("MAE and MultiMAE baseline training uses SEN12MS")
    if not is_jmc and (args.teacher_input != "rgb" or args.no_tokenizer_layernorm):
        parser.error("Teacher and tokenizer ablations are specific to JMC")
    if args.mask_ratio is None:
        args.mask_ratio = 0.75 if is_mae else 0.50
    if not 0 < args.mask_ratio < 1:
        parser.error("--mask-ratio must be between 0 and 1")
    if args.warmup_epochs is None:
        args.warmup_epochs = min(1 if is_jmc else 40, args.epochs)
    sar_channels = 2 if args.dataset == "sen12ms" else 1

    cfg = TrainCfg(
        data_dir=args.data_dir,
        output_root=args.output_root,
        exp_name=args.exp_name or args.arch,
        arch=args.arch,
        in_chans=3 if is_mae else [3, sar_channels],
        dataset=args.dataset,
        teacher_input=args.teacher_input,
        tokenizer_layernorm=not args.no_tokenizer_layernorm,
        num_workers=args.num_workers,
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
        name=args.arch.split("-")[0],
        description=f"{args.arch} pretraining on {args.dataset}\n",
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    trainer = JMCTrainer(cfg) if cfg.arch.startswith("jmc") else BaselineTrainer(cfg)
    trainer.run()
