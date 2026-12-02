"""Train or evaluate JMC on EuroSAT classification or DFC2020 segmentation."""

import argparse
import json
from pathlib import Path

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from jmc.datasets.dfc2020 import DFC2020Dataset
from jmc.models.jmc import jmc_vit_small
from jmc.models.mae import mae_vit_small_patch16
from jmc.models.multimae import multimae_vit_small
from jmc.models.upernet import MultiScaleNeck, UperNetHead
from jmc.utils import ClassificationEvaluator, DistEnv, load_weights
from jmc.utils.segmentation_metrics import SegmentationEvaluator


class EuroSATClassifier(nn.Module):
    def __init__(self, backbone, num_classes, linear_probe):
        super().__init__()
        self.backbone = backbone
        self.linear_probe = linear_probe
        if linear_probe:
            self.backbone.requires_grad_(False)
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.linear_probe:
            self.backbone.eval()
        return self

    def forward(self, image):
        return self.head(self.backbone(image, return_cls_token=True))


class DFCSegmenter(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        dim = backbone.embed_dim
        self.neck = MultiScaleNeck(backbone_channel=dim)
        self.head = UperNetHead(
            in_channels=[dim // 4, dim // 2, dim, dim],
            in_index=[0, 1, 2, 3], channels=dim, num_classes=num_classes,
        )

    def forward(self, image):
        tokens = self.backbone(image, return_cls_token=False)[:, 1:]
        height = image.shape[-2] // self.backbone.patch_size
        width = image.shape[-1] // self.backbone.patch_size
        grid = tokens.transpose(1, 2).reshape(image.shape[0], -1, height, width)
        logits = self.head(self.neck(grid))
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["eurosat", "dfc2020"])
    parser.add_argument("--train-dir", type=Path, help="Training split directory")
    parser.add_argument("--eval-dir", type=Path, required=True, help="Validation or test split directory")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--pretrained-weights", type=Path, help="Pretraining checkpoint")
    weights.add_argument("--eval-checkpoint", type=Path, help="Evaluate a trained downstream checkpoint")
    weights.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--checkpoint-key", choices=["model", "student", "teacher"], default="model")
    parser.add_argument("--backbone", choices=["jmc", "mae", "multimae"], default="jmc")
    parser.add_argument("--sar-channels", type=int, choices=[1, 2], default=2,
                        help="SAR channels of the multimodal checkpoint")
    parser.add_argument("--no-tokenizer-layernorm", action="store_true",
                        help="Load a JMC tokenizer LayerNorm ablation checkpoint")
    parser.add_argument("--linear-probe", action="store_true", help="Freeze the EuroSAT backbone")
    parser.add_argument("--num-classes", type=int, default=11, help="DFC2020 output classes")
    parser.add_argument("--ignore-index", type=int, default=255, help="DFC2020 ignored label ID")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size per process")
    parser.add_argument("--lr", type=float, help="AdamW learning rate")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/downstream"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.eval_checkpoint and not args.train_dir:
        parser.error("--train-dir is required for training")
    if args.linear_probe and (args.task != "eurosat" or args.from_scratch):
        parser.error("--linear-probe requires a pretrained EuroSAT backbone")
    if min(args.epochs, args.batch_size, args.num_classes) < 1 or args.num_workers < 0:
        parser.error("epochs, batch size, and class count must be positive, and num-workers nonnegative")
    if args.task == "dfc2020" and not args.eval_checkpoint and args.batch_size < 2:
        parser.error("DFC2020 training requires a batch size of at least 2 for UperNet batch normalization")
    for checkpoint in (args.pretrained_weights, args.eval_checkpoint):
        if checkpoint and not checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {checkpoint}")
    return args


def build_backbone(args):
    if args.backbone == "mae":
        return mae_vit_small_patch16(mode="finetune", in_chans=3)
    if args.backbone == "multimae":
        return multimae_vit_small(mode="finetune", in_chans=[3, args.sar_channels])
    backbone = jmc_vit_small(mode="finetune", in_chans=[3, args.sar_channels],
                             tokenizer_layernorm=not args.no_tokenizer_layernorm)
    backbone.projector.requires_grad_(False)
    return backbone


def build_dataset(args, root, train=False):
    if args.task == "dfc2020":
        return DFC2020Dataset(root, train=train)
    return ImageFolder(root, transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.ToTensor(),
    ]))


@torch.no_grad()
def evaluate(model, loader, evaluator, env):
    model.eval()
    evaluator.reset()
    for images, targets in loader:
        images, targets = images.to(env.device), targets.to(env.device)
        evaluator.update(model(images), targets)
    if isinstance(evaluator, SegmentationEvaluator) and dist.is_initialized():
        dist.all_reduce(evaluator.confusion_matrix)
    metrics = evaluator()
    return {key: value if isinstance(value, (int, float)) else value.tolist() for key, value in metrics.items()}


def run(args, env):
    train_data = build_dataset(args, args.train_dir, train=True) if not args.eval_checkpoint else None
    eval_data = build_dataset(args, args.eval_dir)
    backbone = build_backbone(args)
    if args.pretrained_weights:
        result = load_weights(backbone, args.pretrained_weights, checkpoint_key=args.checkpoint_key)
        if result.missing_keys:
            raise ValueError(f"Checkpoint is missing backbone keys: {result.missing_keys}")
    if args.task == "eurosat":
        if train_data is not None and train_data.class_to_idx != eval_data.class_to_idx:
            raise ValueError("EuroSAT training and evaluation splits must have identical class folders")
        num_classes = len(eval_data.classes)
        model = EuroSATClassifier(backbone, num_classes, args.linear_probe)
        evaluator = ClassificationEvaluator(num_classes, device=env.device)
    else:
        model = DFCSegmenter(backbone, args.num_classes)
        evaluator = SegmentationEvaluator(args.num_classes, args.ignore_index, device=env.device)
    model.to(env.device)
    # Shard without padding so evaluation counts each example exactly once.
    eval_subset = Subset(eval_data, range(env.rank, len(eval_data), env.world_size))
    eval_loader = DataLoader(eval_subset, batch_size=args.batch_size, num_workers=args.num_workers)
    if args.eval_checkpoint:
        state = torch.load(args.eval_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        metrics = evaluate(model, eval_loader, evaluator, env)
        if env.is_main_process:
            print(json.dumps(metrics, indent=2))
        return

    if env.world_size > 1 and args.task == "dfc2020":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = env.wrap_model(model, find_unused_parameters=True)
    train_loader, sampler = env.make_dataloader(
        train_data, args.batch_size, num_workers=args.num_workers,
        drop_last=args.task == "dfc2020",
    )
    if not len(train_loader):
        raise ValueError("Training split is too small for the selected batch size and process count")
    lr = args.lr if args.lr is not None else (1e-3 if args.task == "eurosat" else 5e-5)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index, reduction="sum")
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        model.train()
        for images, targets in train_loader:
            images, targets = images.to(env.device), targets.to(env.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets) / (targets != args.ignore_index).sum().clamp_min(1)
            loss.backward()
            optimizer.step()
        raw_model = env.unwrap_model(model)
        metrics = evaluate(raw_model, eval_loader, evaluator, env)
        if env.is_main_process:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            summary = json.dumps({"epoch": epoch, **metrics})
            print(summary, flush=True)
            with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(summary + "\n")
            env.save_on_master({"model": raw_model.state_dict()}, args.output_dir / "last_ckpt.pth")


def main():
    args = parse_args()
    env = DistEnv(seed=args.seed)
    if env.world_size > 1:
        env.setup()
    else:
        env.setup_seed()
    try:
        run(args, env)
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
