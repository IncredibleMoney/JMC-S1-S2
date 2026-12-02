import torch
import torch.distributed as dist
import numpy as np
from typing import Optional, Dict, Any

class SegmentationEvaluator:
    def __init__(self, num_classes: int, ignore_index: Optional[int] = None, device: torch.device = None):
        """
        增强型评估器，支持批量统计，并可扩展为分布式评估

        Args:
            num_classes (int): 类别数量（包含背景）
            ignore_index (int, optional): 需要忽略的类别索引（如 255）
            device (torch.device): 计算设备
        """
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device or torch.device('cpu')
        
        # 使用张量存储混淆矩阵: [num_classes, num_classes]
        # 行: GT, 列: Pred
        self.confusion_matrix = torch.zeros((num_classes, num_classes), 
                                            dtype=torch.int64, device=self.device)
        self.batch_metrics = []

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """
        更新混淆矩阵并返回当前 batch 的指标
        
        Args:
            pred: [B, C, H, W] 或 [B, H, W] 预测结果
            target: [B, H, W] GT 标签

        Returns:
            当前 batch 的 metric 字典
        """
        # 生成当前 batch 的混淆矩阵
        batch_matrix = self._compute_batch_confusion(pred, target)
        
        # 累加到全局矩阵
        self.confusion_matrix += batch_matrix.to(self.device)
        
        # 计算并记录当前 batch 指标
        batch_metrics = self._compute_metrics(batch_matrix)
        self.batch_metrics.append(batch_metrics)
        return batch_metrics

    def reset(self):
        """重置所有统计信息"""
        self.confusion_matrix.zero_()
        self.batch_metrics.clear()

    def get_global_metrics(self) -> Dict[str, Any]:
        """
        获取全局统计指标（基于累计的混淆矩阵）
        如需分布式统计，可以在这里加 all_reduce(self.confusion_matrix)
        """
        # 如果要真分布式全局指标，可以取消下面注释
        # if dist.is_available() and dist.is_initialized():
        #     dist.all_reduce(self.confusion_matrix)
        return self._compute_metrics(self.confusion_matrix)

    def get_batch_metrics(self) -> Dict[str, Any]:
        """获取所有 batch 指标的平均值（按 batch 维度做 mean）"""
        if not self.batch_metrics:
            return {}
        
        return {
            key: np.mean([m[key] for m in self.batch_metrics], axis=0)
            for key in self.batch_metrics[0]
        }

    def _compute_batch_confusion(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算单个 batch 的混淆矩阵"""
        # 若 target 是 [B,1,H,W]，压掉通道维（防御性写法）
        if target.ndim == 4 and target.size(1) == 1:
            target = target[:, 0]

        if pred.ndim > target.ndim:
            pred = pred.argmax(dim=1)

        # 过滤忽略的像素
        if self.ignore_index is not None:
            mask = (target != self.ignore_index)
            pred = pred[mask]
            target = target[mask]

        # 展平张量
        pred = pred.reshape(-1)
        target = target.reshape(-1).long()

        if pred.numel() == 0:
            # 全是 ignore_index 的极端情况，返回全 0 矩阵
            return torch.zeros(
                (self.num_classes, self.num_classes),
                dtype=torch.int64,
                device=pred.device
            )

        # 计算混淆矩阵
        indices = self.num_classes * target + pred
        return torch.bincount(
            indices,
            minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def _compute_metrics(self, matrix: torch.Tensor) -> Dict[str, Any]:
        """核心指标计算逻辑（支持 IoU / mAcc / total_acc / F1 等）"""
        matrix = matrix.float()
        tp = torch.diag(matrix)          # [C]
        sum_a = matrix.sum(dim=1)        # GT 每类像素数
        sum_b = matrix.sum(dim=0)        # Pred 每类像素数
        
        eps = 1e-7

        # IoU
        iou = tp / (sum_a + sum_b - tp + eps)     # [C]

        # per-class accuracy (也可理解为 per-class recall)
        accuracy = tp / (sum_a + eps)            # [C]

        # precision / recall / F1
        precision = tp / (sum_b + eps)           # [C]
        recall = accuracy                        # 为了语义清晰再给一个别名
        f1 = 2 * precision * recall / (precision + recall + eps)

        # 过滤需要忽略的类别（没有 GT 像素的类不参与 macro 统计）
        valid = sum_a > 0
        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            valid[self.ignore_index] = False

        miou = iou[valid].mean().item() if valid.any() else 0.0
        macc = accuracy[valid].mean().item() if valid.any() else 0.0
        mf1 = f1[valid].mean().item() if valid.any() else 0.0

        total_acc = (tp.sum() / matrix.sum().clamp_min(eps)).item()

        return {
            'miou': miou,                         # mean IoU
            'macc': macc,                         # mean per-class accuracy
            'mf1': mf1,                           # mean per-class F1
            'total_acc': total_acc,               # 全像素准确率（= micro-F1 对单标签分割）
            'iou': iou.cpu().numpy(),             # per-class IoU
            'accuracy': accuracy.cpu().numpy(),   # per-class accuracy / recall
            'precision': precision.cpu().numpy(), # per-class precision
            'recall': recall.cpu().numpy(),       # per-class recall
            'f1': f1.cpu().numpy(),               # per-class F1
        }

    def __str__(self):
        metrics = self.get_global_metrics()
        return (f"Global Metrics:\n"
                f"mIoU: {metrics['miou']:.4f}\n"
                f"mAcc: {metrics['macc']:.4f}\n"
                f"mF1: {metrics['mf1']:.4f}\n"
                f"Total Acc: {metrics['total_acc']:.4f}")

    def __call__(self):
        return self.get_global_metrics()
