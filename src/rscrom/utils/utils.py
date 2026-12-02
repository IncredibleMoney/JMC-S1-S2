# Copyright (c) Facebook, Inc. and its affiliates.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Misc functions.

Mostly copy-paste from torchvision references or other public repos like DETR:
https://github.com/facebookresearch/detr/blob/master/util/misc.py
"""
import os
import sys
import time
import math
import random
import datetime
import subprocess
from collections import defaultdict, deque

import PIL
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from PIL import ImageFilter, ImageOps
from typing import Dict, Optional, OrderedDict, Tuple, Union
import torch.nn.functional as F
import argparse
import logging
import datetime
def setup_logging(output_dir: str, is_main: bool):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        return
    if is_main:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        os.makedirs(output_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(output_dir, "training.log"))
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    else:
        logger.addHandler(logging.NullHandler())


def get_current_time(exact=False) -> str:
    if exact:
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        return datetime.datetime.now().strftime("%Y%m%d")








@torch.jit.script
def resize_pos_embed(
    pos_embed: torch.Tensor,
    src_shape: Tuple[int, int],  # 保持输入为Tuple[int]
    dst_shape: Tuple[int, int],
    mode: str = 'bicubic',
    num_extra_tokens: int = 1
) -> torch.Tensor:
    # 将Python元组转换为张量进行比较
    src_tensor = torch.tensor(src_shape, dtype=torch.int64, device=pos_embed.device)
    dst_tensor = torch.tensor(dst_shape, dtype=torch.int64, device=pos_embed.device)
    
    # 张量化的形状比较
    shape_equal = torch.all(torch.eq(src_tensor, dst_tensor))
    
    # 兼容TorchScript的条件判断
    if bool(shape_equal.item()):  # 转换为Python布尔值
        return pos_embed

    # 维度验证（保持原有逻辑）
    torch._assert(pos_embed.ndim == 3, "shape of pos_embed must be [1, L, C]")
    
    # 张量化的长度验证
    _, L, C = pos_embed.shape
    src_h, src_w = src_shape
    expected_length = src_h * src_w + num_extra_tokens
    
    # 使用Tensor-based断言
    torch._assert(
        torch.eq(torch.tensor(L), torch.tensor(expected_length)),
        f"Length mismatch: pos_embed length {L}, expected {expected_length}"
    )

    # 后续处理保持不变
    extra_tokens = pos_embed[:, :num_extra_tokens]
    src_weight = pos_embed[:, num_extra_tokens:]
    src_weight = src_weight.reshape(1, src_h, src_w, C).permute(0, 3, 1, 2)

    # 插值操作（保持float32转换）
    dst_weight = F.interpolate(
        src_weight.float(),
        size=tuple(dst_shape),  # 显式转换为tuple
        mode=mode,
        align_corners=False
    )
    
    # 结果处理
    dst_weight = torch.flatten(dst_weight, 2).transpose(1, 2)
    return torch.cat((extra_tokens, dst_weight.to(src_weight.dtype)), dim=1)


import logging


def _load_checkpoint(path):
    # Older JMC checkpoints stored NumPy float64 learning rates and weight decays.
    numpy_core = np._core if hasattr(np, "_core") else np.core
    scalar = numpy_core.multiarray.scalar
    legacy_globals = [
        (scalar, "numpy.core.multiarray.scalar"),
        (scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(legacy_globals):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_weights(model, pretrained_weights, checkpoint_key='model',replace_name='backbone.'):
    msg = ''
    if pretrained_weights is None:
        return f'No pretrained weights provided'
    if os.path.isfile(pretrained_weights):
        state_dict = _load_checkpoint(pretrained_weights)
        epoch = state_dict.get('epoch', -1)
        if isinstance(checkpoint_key, tuple):
            checkpoint_key = next((key for key in checkpoint_key if key in state_dict), None)
        if checkpoint_key is not None and checkpoint_key in state_dict:
            logging.info(f"Take key {checkpoint_key} in provided checkpoint dict")
            state_dict = state_dict[checkpoint_key]
            logging.info(state_dict.keys())
        # remove `module.` prefix
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        # replace name if needed
        if replace_name is not None:
            state_dict = {k.replace(replace_name, ""): v for k, v in state_dict.items()}
        msg = model.load_state_dict(state_dict, strict=False)
        logging.info('Pretrained weights found at {} and loaded with msg: {}'.format(pretrained_weights, msg))
    elif isinstance(pretrained_weights, OrderedDict) or isinstance(pretrained_weights, dict):
        state_dict = pretrained_weights
        # remove `module.` prefix
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        # replace name if needed    
        if replace_name is not None:
            state_dict = {k.replace(replace_name, ""): v for k, v in state_dict.items()}
        msg = model.load_state_dict(state_dict, strict=False)
        logging.info('Pretrained weights loaded with msg: {}'.format( msg))

    # logging.info(f"从检查点 {pretrained_weights} 恢复，轮次: {epoch}")
    return msg


    
def get_gradients_norm(model):
    total_norm = 0.0
    for name, p in model.named_parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
            
    return total_norm
              
        

def clip_gradients(model, clip):
    norms = []
    for name, p in model.named_parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            norms.append(param_norm.item())
            clip_coef = clip / (param_norm + 1e-6)
            if clip_coef < 1:
                p.grad.data.mul_(clip_coef)
    return norms


def cancel_gradients_last_layer(epoch, model, freeze_last_layer):
    if epoch >= freeze_last_layer:
        return
    for n, p in model.named_parameters():
        if "last_layer" in n:
            p.grad = None


def restart_from_checkpoint(ckp_path, run_variables=None, **kwargs):
    """
    Re-start from checkpoint
    """
    if not os.path.isfile(ckp_path):
        return
    print("Found checkpoint at {}".format(ckp_path))

    # open checkpoint file
    checkpoint = _load_checkpoint(ckp_path)

    # key is what to look for in the checkpoint file
    # value is the object to load
    # example: {'state_dict': model}
    for key, value in kwargs.items():
        if key in checkpoint and value is not None:
            try:
                msg = value.load_state_dict(checkpoint[key], strict=False)
                print("=> loaded '{}' from checkpoint '{}' with msg {}".format(key, ckp_path, msg))
            except TypeError:
                try:
                    msg = value.load_state_dict(checkpoint[key])
                    print("=> loaded '{}' from checkpoint: '{}'".format(key, ckp_path))
                except ValueError:
                    print("=> failed to load '{}' from checkpoint: '{}'".format(key, ckp_path))
        else:
            print("=> key '{}' not found in checkpoint: '{}'".format(key, ckp_path))

    # re load variable important for the run
    if run_variables is not None:
        for var_name in run_variables:
            if var_name in checkpoint:
                run_variables[var_name] = checkpoint[var_name]


def cosine_scheduler(base_value, final_value, epochs, niter_per_ep,
                     warmup_epochs=0, start_warmup_value=0, warmup_iters=None):
    warmup_schedule = np.array([])
    if warmup_iters is None:
        warmup_iters = warmup_epochs * niter_per_ep
    warmup_iters = int(warmup_iters)
    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    FALSY_STRINGS = {"off", "false", "0"}
    TRUTHY_STRINGS = {"on", "true", "1"}
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")


def fix_random_seeds(seed=31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.6f} ({global_avg:.6f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


def reduce_dict(input_dict, average=True):
    """
    Args:
        input_dict (dict): all the values will be reduced
        average (bool): whether to do average or sum
    Reduce the values in the dictionary from all processes so that all processes
    have the averaged results. Returns a dict with the same fields as
    input_dict, after reduction.
    """
    world_size = get_world_size()
    if world_size < 2:
        return input_dict
    with torch.no_grad():
        names = []
        values = []
        # sort the keys so that they are consistent across processes
        for k in sorted(input_dict.keys()):
            names.append(k)
            values.append(input_dict[k])
        values = torch.stack(values, dim=0)
        dist.all_reduce(values)
        if average:
            values /= world_size
        reduced_dict = {k: v for k, v in zip(names, values)}
    return reduced_dict


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.6f}')
        data_time = SmoothedValue(fmt='{avg:.6f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        if torch.cuda.is_available():
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}',
                'max mem: {memory:.0f}'
            ])
        else:
            log_msg = self.delimiter.join([
                header,
                '[{0' + space_fmt + '}/{1}]',
                'eta: {eta}',
                '{meters}',
                'time: {time}',
                'data: {data}'
            ])
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.6f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))

def get_sha():
    # 获取当前脚本所在目录的路径
    cwd = os.path.dirname(os.path.abspath(__file__))

    # 辅助函数：执行命令并返回输出结果
    def _run(command):
        # 执行传入的命令，并返回输出结果，解码为 ASCII 字符串并去除多余的空白字符
        return subprocess.check_output(command, cwd=cwd).decode('ascii').strip()

    # 初始化 Git 信息
    sha = 'N/A'  # 提交的 SHA，默认设置为 'N/A'
    diff = "clean"  # 未提交的更改状态，默认是 "clean"
    branch = 'N/A'  # 当前 Git 分支，默认设置为 'N/A'

    try:
        # 获取当前的提交哈希（SHA）
        sha = _run(['git', 'rev-parse', 'HEAD'])
        
        # 执行 'git diff' 命令，检查工作区是否有未提交的更改
        subprocess.check_output(['git', 'diff'], cwd=cwd)
        
        # 获取未提交的差异信息，检查是否有未提交的更改
        diff = _run(['git', 'diff-index', 'HEAD'])
        
        # 如果有未提交的更改，设置为 "has uncommited changes"，否则为 "clean"
        diff = "has uncommited changes" if diff else "clean"
        
        # 获取当前的 Git 分支名
        branch = _run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    except Exception:
        # 如果 Git 命令失败（例如不是 Git 仓库），不做处理，保持默认值
        pass
    
    # 格式化消息字符串，包含 sha（提交哈希）、diff（是否有未提交更改）和 branch（当前分支）
    message = f"sha: {sha}, status: {diff}, branch: {branch}"

    # 返回最终的 Git 信息
    return message


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def init_distributed_mode(args):
    # launched with torch.distributed.launch
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    # launched with submitit on a slurm cluster
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    # launched naively with `python main_dino.py`
    # we manually add MASTER_ADDR and MASTER_PORT to env variables
    elif torch.cuda.is_available():
        print('Will run the code on one GPU.')
        args.rank, args.gpu, args.world_size = 0, 0, 1
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29500'
    else:
        print('Does not support training without GPU.')
        sys.exit(1)

    dist.init_process_group(
        backend="nccl",
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
    )

    torch.cuda.set_device(args.gpu)
    print('| distributed init (rank {}): {}'.format(
        args.rank, args.dist_url), flush=True)
    dist.barrier()
    setup_for_distributed(args.rank == 0)


# def accuracy(output, target, topk=(1,)):
#     """Computes the accuracy over the k top predictions for the specified values of k"""
#     maxk = max(topk)
#     batch_size = target.size(0)
    # _, pred = output.topk(maxk, 1, True, True)
    # pred = pred.t()
    # correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    # return tuple([correct[:k].reshape(-1).float().sum(0) * 100. / batch_size for k in topk])

def multi_class_accuracy(output, target, threshold=0.5):
    """
    专门用于多标签分类的指标计算 (F1, Precision, Recall)
    基于阈值（默认 0.5）将概率转换为 0/1 预测
    """
    with torch.no_grad():
        # 1. 转换预测值
        # output 是 logits, 需要先经过 sigmoid 变成 0-1 概率
        probs = torch.sigmoid(output)
        preds = (probs > threshold).float()
        target = target.float()

        # 2. 计算 TP, FP, FN
        # TP: 预测为1且真实为1
        tp = (preds * target).sum(dim=0)
        # FP: 预测为1且真实为0
        fp = (preds * (1 - target)).sum(dim=0)
        # FN: 预测为0且真实为1
        fn = ((1 - preds) * target).sum(dim=0)

        # 3. 计算每一类的 Precision, Recall, F1
        # 加上 1e-7 防止除以 0
        precision_per_class = tp / (tp + fp + 1e-7)
        recall_per_class = tp / (tp + fn + 1e-7)
        f1_per_class = 2 * (precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + 1e-7)

        # 4. 计算 Macro Average (宏观平均，即图片顶部的总分)
        macro_precision = precision_per_class.mean()
        macro_recall = recall_per_class.mean()
        macro_f1 = f1_per_class.mean()

        return macro_f1, macro_precision, macro_recall


def accuracy(output, target, topk=(1,), threshold=0.5,multi_label=False):
    """
    集成版：自动适配单标签/多标签，并返回 TopK 和 多标签宏观指标
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # 获取 Top-K 索引
        _, pred = output.topk(maxk, 1, True, True)

        # --- 分支 A: 单标签分类 ---
        if target.ndim == 1 and not multi_label:
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            
            res = []
            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size))
            result_dict= {f'Top-{k}': res[i] for i, k in enumerate(topk)}
            return  result_dict # 返回 (acc1, acc5, ...)

        # --- 分支 B: 多标签分类 ---
        else:
            # 1. 计算 Precision@K (基于排序)
            correct_at_k = torch.gather(target, 1, pred)
            topk_res = []
            for k in topk:
                correct_k = correct_at_k[:, :k].reshape(-1).float().sum(0, keepdim=True)
                topk_res.append(correct_k.mul_(100.0 / (batch_size * k)))
            
            # 2. 调用 multi_class_accuracy 计算图片中的指标 (基于阈值)
            f1, prec, recall = multi_class_accuracy(output, target, threshold)
            topk_res.extend([f1 * 100, prec * 100, recall * 100])
            result_dict={
                f'Top-{k}': topk_res[i] for i, k in enumerate(topk)
            }
            result_dict.update({
                'F1': topk_res[-3],
                'Precision': topk_res[-2],
                'Recall': topk_res[-1],
            })
            return result_dict
            # 统一乘以 100 以保持单位一致 (百分制)
            # 或者保持小数形式，取决于你的日志习惯


class ClassificationEvaluator:
    def __init__(
        self,
        num_classes: int,
        top_k: int = 5,
        device: Optional[torch.device] = None,
        multi_label: bool = False,
        threshold: float = 0.5,
        ignore_empty_classes: bool = True,
        best_metric_key: Optional[str] = None,
    ):
        """
        图像分类评估器（支持单标签 + 多标签）
        Args:
            num_classes (int): 类别数量 C
            top_k (int): Top-K（单标签：TopK Acc；多标签：P@K）
            device (torch.device): 计算设备
            multi_label (bool): 是否多标签模式（也可在 update 中根据 target.ndim 自动判断）
            threshold (float): 多标签阈值（sigmoid(prob) > threshold 判为 1）
            ignore_empty_classes (bool): 多标签 macro 计算时是否忽略验证集中从未出现正样本的类（tp+fn==0）
            best_metric_key (str|None): 用于 best model 选择的指标 key。
                默认: 单标签 "Total_Acc"，多标签 "F1_micro"
        """
        self.num_classes = num_classes
        self.top_k = top_k
        self.threshold = threshold
        self.ignore_empty_classes = ignore_empty_classes

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.multi_label = multi_label

        if best_metric_key is not None:
            self.best_metric_key = best_metric_key
        else:
            self.best_metric_key = "F1_micro" if multi_label else "Total_Acc"

        # -------- 单标签统计 --------
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.long, device=self.device)
        self.top_k_correct = torch.tensor(0, dtype=torch.long, device=self.device)
        self.total_samples = torch.tensor(0, dtype=torch.long, device=self.device)

        # -------- 多标签统计（按类累计 TP/FP/FN）--------
        self.tp = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        self.fp = torch.zeros(num_classes, dtype=torch.long, device=self.device)
        self.fn = torch.zeros(num_classes, dtype=torch.long, device=self.device)

        # 多标签 P@K：累计“命中数”和“分母”
        self.p_at_k_correct = torch.tensor(0, dtype=torch.long, device=self.device)
        self.p_at_k_denom = torch.tensor(0, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def update(self, pred_logits: torch.Tensor, target: torch.Tensor, multi_label: Optional[bool] = None):
        """
        更新指标状态
        Args:
            pred_logits: 模型输出 logits (N, C)
            target:
              - 单标签: (N,) int64 类别 id
              - 多标签: (N, C) {0,1} 或者 {0.,1.}（会被二值化）
            multi_label: 可覆盖构造时的 multi_label 设置；若为 None 则：
                        target.ndim==2 -> 多标签，否则单标签
        """
        pred_logits = pred_logits.to(self.device)
        target = target.to(self.device)

        ml = self.multi_label if multi_label is None else multi_label
        if multi_label is None:
            ml = (target.ndim == 2)

        N, C = pred_logits.shape
        if C != self.num_classes:
            raise ValueError(f"pred_logits has C={C}, but evaluator num_classes={self.num_classes}")

        k = min(self.top_k, self.num_classes)

        if not ml:
            # ===================== 单标签 =====================
            if target.ndim != 1:
                raise ValueError(f"single-label expects target.ndim==1, got {target.ndim}")

            # Top-K Acc
            _, pred_indices = pred_logits.topk(k, dim=1, largest=True, sorted=True)  # (N, k)
            correct = pred_indices.eq(target.view(-1, 1).expand_as(pred_indices))
            self.top_k_correct += correct.any(dim=1).sum()
            self.total_samples += target.size(0)

            # Confusion matrix (Top-1)
            pred_top1 = pred_logits.argmax(dim=1)
            indices = self.num_classes * target + pred_top1
            batch_matrix = torch.bincount(indices, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
            self.confusion_matrix += batch_matrix

        else:
            # ===================== 多标签 =====================
            if target.ndim != 2:
                raise ValueError(f"multi-label expects target.ndim==2, got {target.ndim}")

            # 1) P@K（按 logit 排序，取前 K 个类别）
            _, pred_indices = pred_logits.topk(k, dim=1, largest=True, sorted=True)  # (N, k)
            tgt01 = (target > 0.5).to(torch.long)  # 强制二值
            hits = torch.gather(tgt01, 1, pred_indices)  # (N, k) in {0,1}
            self.p_at_k_correct += hits.sum()
            self.p_at_k_denom += torch.tensor(N * k, dtype=torch.long, device=self.device)

            # 2) 阈值预测（sigmoid -> 0/1），累计 TP/FP/FN（按类）
            probs = torch.sigmoid(pred_logits.float())
            preds01 = (probs > self.threshold).to(torch.long)  # (N, C)
            tgt01 = tgt01.to(torch.long)

            self.tp += (preds01 & tgt01).sum(dim=0)
            self.fp += (preds01 & (1 - tgt01)).sum(dim=0)
            self.fn += ((1 - preds01) & tgt01).sum(dim=0)

            # 兼容：total_samples 也记录下样本数（有时日志会用）
            self.total_samples += torch.tensor(N, dtype=torch.long, device=self.device)

    def synchronize_between_processes(self):
        """分布式同步（SUM）"""
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.confusion_matrix, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.top_k_correct, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.total_samples, op=dist.ReduceOp.SUM)

            dist.all_reduce(self.tp, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.fp, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.fn, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.p_at_k_correct, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.p_at_k_denom, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def compute_metrics(self) -> Dict[str, Union[float, np.ndarray]]:
        """
        计算评估指标
        - 单标签：Total Acc / TopK Acc + macro(P/R/F1)（来自混淆矩阵）
        - 多标签：P@K + macro(P/R/F1)（来自 TP/FP/FN）
        """
        eps = 1e-7

        # 先同步再判断，避免分布式训练中某些进程本地缓冲区为空而误判
        if dist.is_available() and dist.is_initialized():
            self.synchronize_between_processes()

        is_multilabel_used = (self.p_at_k_denom.item() > 0) or (self.tp.sum().item() + self.fp.sum().item() + self.fn.sum().item() > 0)

        if not is_multilabel_used:
            # ===================== 单标签指标 =====================
            matrix = self.confusion_matrix.float()
            tp = torch.diag(matrix)
            fp = matrix.sum(dim=0) - tp
            fn = matrix.sum(dim=1) - tp

            precision = tp / (tp + fp).clamp(min=eps)
            recall = tp / (tp + fn).clamp(min=eps)
            f1 = 2 * (precision * recall) / (precision + recall).clamp(min=eps)

            macro_precision = torch.nanmean(precision).item()
            macro_recall = torch.nanmean(recall).item()
            macro_f1 = torch.nanmean(f1).item()

            total_acc = (tp.sum() / matrix.sum().clamp(min=eps)).item()
            top_k_acc = (self.top_k_correct.float() / self.total_samples.float().clamp(min=eps)).item()

            result = {
                "Total_Acc": total_acc,
                "Top_1_Acc": total_acc,
                f"Top_{self.top_k}_Acc": top_k_acc,
                "Precision_macro": macro_precision,
                "Recall_macro": macro_recall,
                "F1_macro": macro_f1,
                "Per_Class_Precision": precision.cpu().numpy(),
                "Per_Class_Recall": recall.cpu().numpy(),
                "Per_Class_F1": f1.cpu().numpy(),
            }
            result["best_metric"] = result.get(self.best_metric_key, total_acc)
            return result

        # ===================== 多标签指标 =====================
        tp = self.tp.float()
        fp = self.fp.float()
        fn = self.fn.float()

        precision = tp / (tp + fp).clamp(min=eps)
        recall = tp / (tp + fn).clamp(min=eps)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=eps)

        if self.ignore_empty_classes:
            support = tp + fn  # 真实正样本数
            mask = support > 0
            if mask.any():
                macro_precision = precision[mask].mean().item()
                macro_recall = recall[mask].mean().item()
                macro_f1 = f1[mask].mean().item()
            else:
                macro_precision = 0.0
                macro_recall = 0.0
                macro_f1 = 0.0
        else:
            macro_precision = torch.nanmean(precision).item()
            macro_recall = torch.nanmean(recall).item()
            macro_f1 = torch.nanmean(f1).item()

        # Micro（可选但很常用）
        tp_sum = tp.sum()
        fp_sum = fp.sum()
        fn_sum = fn.sum()
        micro_precision = (tp_sum / (tp_sum + fp_sum).clamp(min=eps)).item()
        micro_recall = (tp_sum / (tp_sum + fn_sum).clamp(min=eps)).item()
        micro_f1 = (2 * tp_sum / (2 * tp_sum + fp_sum + fn_sum).clamp(min=eps)).item()

        p_at_k = (self.p_at_k_correct.float() / self.p_at_k_denom.float().clamp(min=eps)).item() if self.p_at_k_denom.item() > 0 else 0.0

        result = {
            f"P@{self.top_k}": p_at_k,
            f"Top_{self.top_k}_Acc": p_at_k,

            "Precision_macro": macro_precision,
            "Recall_macro": macro_recall,
            "F1_macro": macro_f1,

            "Precision_micro": micro_precision,
            "Recall_micro": micro_recall,
            "F1_micro": micro_f1,

            "Per_Class_Precision": precision.cpu().numpy(),
            "Per_Class_Recall": recall.cpu().numpy(),
            "Per_Class_F1": f1.cpu().numpy(),
            "TP_per_class": tp.cpu().numpy(),
            "FP_per_class": fp.cpu().numpy(),
            "FN_per_class": fn.cpu().numpy(),
        }
        result["best_metric"] = result.get(self.best_metric_key, micro_f1)
        return result

    def __call__(self):
        return self.compute_metrics()

    def reset(self):
        # 单标签
        self.confusion_matrix.zero_()
        self.top_k_correct.zero_()
        self.total_samples.zero_()

        # 多标签
        self.tp.zero_()
        self.fp.zero_()
        self.fn.zero_()
        self.p_at_k_correct.zero_()
        self.p_at_k_denom.zero_()

        
        
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class LARS(torch.optim.Optimizer):
    """
    Almost copy-paste from https://github.com/facebookresearch/barlowtwins/blob/main/main.py
    """
    def __init__(self, params, lr=0, weight_decay=0, momentum=0.9, eta=0.001,
                 weight_decay_filter=None, lars_adaptation_filter=None):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                        eta=eta, weight_decay_filter=weight_decay_filter,
                        lars_adaptation_filter=lars_adaptation_filter)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                dp = p.grad

                if dp is None:
                    continue

                if p.ndim != 1:
                    dp = dp.add(p, alpha=g['weight_decay'])

                if p.ndim != 1:
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(param_norm > 0.,
                                    torch.where(update_norm > 0,
                                                (g['eta'] * param_norm / update_norm), one), one)
                    dp = dp.mul(q)

                param_state = self.state[p]
                if 'mu' not in param_state:
                    param_state['mu'] = torch.zeros_like(p)
                mu = param_state['mu']
                mu.mul_(g['momentum']).add_(dp)

                p.add_(mu, alpha=-g['lr'])


class MultiCropWrapper(nn.Module):
    """
    Perform forward pass separately on each resolution input.
    The inputs corresponding to a single resolution are clubbed and single
    forward is run on the same resolution inputs. Hence we do several
    forward passes = number of different resolutions used. We then
    concatenate all the output features and run the head forward on these
    concatenated features.
    """
    def __init__(self, backbone, head):
        super(MultiCropWrapper, self).__init__()
        # disable layers dedicated to ImageNet labels classification
        backbone.fc, backbone.head = nn.Identity(), nn.Identity()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        # convert to list
        if not isinstance(x, list):
            x = [x]
        idx_crops = torch.cumsum(torch.unique_consecutive(
            torch.tensor([inp.shape[-1] for inp in x]),
            return_counts=True,
        )[1], 0)
        start_idx, output = 0, torch.empty(0).to(x[0].device)
        print('idx_crops:', idx_crops)
        for end_idx in idx_crops:
            _out = self.backbone(torch.cat(x[start_idx: end_idx]))
            # The output is a tuple with XCiT model. See:
            # https://github.com/facebookresearch/xcit/blob/master/xcit.py#L404-L405
            if isinstance(_out, tuple):
                _out = _out[0]
            print(f"Backbone output shape: {_out.shape}")
            # accumulate outputs
            output = torch.cat((output, _out))
            start_idx = end_idx
        # Run the head forward on the concatenated features.
        print(f"Concatenated backbone output shape: {output.shape}")
        return self.head(output)


def get_params_groups(model, param_name=None):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)

        else:
            regularized.append(param)
        if param_name is not None:
            if param_name in name:
                not_regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]


def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False


class PCA():
    """
    Class to  compute and apply PCA.
    """
    def __init__(self, dim=256, whit=0.5):
        self.dim = dim
        self.whit = whit
        self.mean = None

    def train_pca(self, cov):
        """
        Takes a covariance matrix (np.ndarray) as input.
        """
        d, v = np.linalg.eigh(cov)
        eps = d.max() * 1e-5
        n_0 = (d < eps).sum()
        if n_0 > 0:
            d[d < eps] = eps

        # total energy
        totenergy = d.sum()

        # sort eigenvectors with eigenvalues order
        idx = np.argsort(d)[::-1][:self.dim]
        d = d[idx]
        v = v[:, idx]

        print("keeping %.2f %% of the energy" % (d.sum() / totenergy * 100.0))

        # for the whitening
        d = np.diag(1. / d**self.whit)

        # principal components
        self.dvt = np.dot(d, v.T)

    def apply(self, x):
        # input is from numpy
        if isinstance(x, np.ndarray):
            if self.mean is not None:
                x -= self.mean
            return np.dot(self.dvt, x.T).T

        # input is from torch and is on GPU
        if x.is_cuda:
            if self.mean is not None:
                x -= torch.cuda.FloatTensor(self.mean)
            return torch.mm(torch.cuda.FloatTensor(self.dvt), x.transpose(0, 1)).transpose(0, 1)

        # input if from torch, on CPU
        if self.mean is not None:
            x -= torch.FloatTensor(self.mean)
        return torch.mm(torch.FloatTensor(self.dvt), x.transpose(0, 1)).transpose(0, 1)


def compute_ap(ranks, nres):
    """
    Computes average precision for given ranked indexes.
    Arguments
    ---------
    ranks : zerro-based ranks of positive images
    nres  : number of positive images
    Returns
    -------
    ap    : average precision
    """

    # number of images ranked by the system
    nimgranks = len(ranks)

    # accumulate trapezoids in PR-plot
    ap = 0

    recall_step = 1. / nres

    for j in np.arange(nimgranks):
        rank = ranks[j]

        if rank == 0:
            precision_0 = 1.
        else:
            precision_0 = float(j) / rank

        precision_1 = float(j + 1) / (rank + 1)

        ap += (precision_0 + precision_1) * recall_step / 2.

    return ap


def compute_map(ranks, gnd, kappas=[]):
    """
    Computes the mAP for a given set of returned results.
         Usage:
           map = compute_map (ranks, gnd)
                 computes mean average precsion (map) only
           map, aps, pr, prs = compute_map (ranks, gnd, kappas)
                 computes mean average precision (map), average precision (aps) for each query
                 computes mean precision at kappas (pr), precision at kappas (prs) for each query
         Notes:
         1) ranks starts from 0, ranks.shape = db_size X #queries
         2) The junk results (e.g., the query itself) should be declared in the gnd stuct array
         3) If there are no positive images for some query, that query is excluded from the evaluation
    """

    map = 0.
    nq = len(gnd) # number of queries
    aps = np.zeros(nq)
    pr = np.zeros(len(kappas))
    prs = np.zeros((nq, len(kappas)))
    nempty = 0

    for i in np.arange(nq):
        qgnd = np.array(gnd[i]['ok'])

        # no positive images, skip from the average
        if qgnd.shape[0] == 0:
            aps[i] = float('nan')
            prs[i, :] = float('nan')
            nempty += 1
            continue

        try:
            qgndj = np.array(gnd[i]['junk'])
        except:
            qgndj = np.empty(0)

        # sorted positions of positive and junk images (0 based)
        pos  = np.arange(ranks.shape[0])[np.in1d(ranks[:,i], qgnd)]
        junk = np.arange(ranks.shape[0])[np.in1d(ranks[:,i], qgndj)]

        k = 0;
        ij = 0;
        if len(junk):
            # decrease positions of positives based on the number of
            # junk images appearing before them
            ip = 0
            while (ip < len(pos)):
                while (ij < len(junk) and pos[ip] > junk[ij]):
                    k += 1
                    ij += 1
                pos[ip] = pos[ip] - k
                ip += 1

        # compute ap
        ap = compute_ap(pos, len(qgnd))
        map = map + ap
        aps[i] = ap

        # compute precision @ k
        pos += 1 # get it to 1-based
        for j in np.arange(len(kappas)):
            kq = min(max(pos), kappas[j]); 
            prs[i, j] = (pos <= kq).sum() / kq
        pr = pr + prs[i, :]

    map = map / (nq - nempty)
    pr = pr / (nq - nempty)

    return map, aps, pr, prs


def multi_scale(samples, model):
    v = None
    for s in [1, 1/2**(1/2), 1/2]:  # we use 3 different scales
        if s == 1:
            inp = samples.clone()
        else:
            inp = nn.functional.interpolate(samples, scale_factor=s, mode='bilinear', align_corners=False)
        feats = model(inp).clone()
        if v is None:
            v = feats
        else:
            v += feats
    v /= 3
    v /= v.norm()
    return v


import numpy as np

import torch

# --------------------------------------------------------
# 2D sine-cosine position embedding
# References:
# Transformer: https://github.com/tensorflow/models/blob/master/official/nlp/transformer/model_utils.py
# MoCo v3: https://github.com/facebookresearch/moco-v3

# --------------------------------------------------------
def get_2d_sincos_pos_embed_tensor(embed_dim, grid_size, cls_token=False):
    pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token)
    return torch.from_numpy(pos_embed).float()
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


# --------------------------------------------------------
# Interpolate position embeddings for high-resolution
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(model, checkpoint_model):
    if 'pos_embed' in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model['pos_embed']
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        # height (== width) for the new position embedding
        new_size = int(num_patches ** 0.5)
        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model['pos_embed'] = new_pos_embed

# return all the 
def get_all_directories(path):
    directories = []
    for root, dirs, files in os.walk(path):
        for dir_name in dirs:
            dir_path = os.path.join(root, dir_name)
            directories.append(dir_path)
    return directories

from PIL import Image
import matplotlib.pyplot as plt

def save_img_from_tensor(tensor:torch.Tensor,save_path:str,index:int =-1,normalize:bool =True):
    """
    Save a tensor as an image file.
    Args:
        tensor (torch.Tensor): The input tensor to be saved as an image. 
                               It should have shape (C, H, W) and values in the range [0, 1].
    """
    #RGB
    save_indices=[0,1,2]
    # Ensure the tensor is on CPU and convert to numpy array
    img_arrays = tensor.detach().cpu().numpy()
    if len(img_arrays.shape) !=4:
        img_arrays = np.expand_dims(img_arrays, axis=0)

    batch_num = img_arrays.shape[0]
    if index >= batch_num or index < 0:
        i = random.randint(0, batch_num - 1)
    else:
        i = index
    img_array = img_arrays[i]
    # Transpose the array from (C, H, W) to (H, W, C)
    img_array = np.transpose(img_array, (1, 2, 0))
    # denormalize if needed
    #(0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    #S1 mean: [0.5314725213629343, 0.42714193033666087]
    # S1 std:  [0.17917465947554354, 0.15669566073242783]
    # S2 mean: [0.11240702673562387, 0.11260086309849643, 0.12167008656928939]
    # S2 std:  [0.11240702673562387, 0.11260086309849643, 0.12167008656928939]
    if img_array.shape[2] == 2:
        mean = np.array([0.5314725213629343, 0.42714193033666087])
        std = np.array([0.17917465947554354, 0.15669566073242783])
    elif img_array.shape[2] == 3:
        mean = np.array([0.11240702673562387, 0.11260086309849643, 0.12167008656928939])
        std = np.array([0.09272561522737964, 0.07127158034556433, 0.07115266533745078])
    if normalize:
        img_array = (img_array * std) + mean
    img_array = np.clip(img_array, 0, 1)
    if img_array.shape[2] == 2:
        vv = img_array[...,0]
        vh = img_array[...,1]
        plt.subplot(1,2,1)
        plt.imshow(vv,cmap='gray')
        plt.title('VV')
        plt.subplot(1,2,2)
        plt.imshow(vh,cmap='gray')
        plt.title('VH')
        save_name = os.path.basename(save_path).split('.')[0]
        _save_path = os.path.dirname(save_path) + f'/{save_name}_batch{i}_vv_vh.png'
        plt.savefig(_save_path)
        return

        
    # Scale the pixel values to [0, 255] and convert to uint8
    img_array = (img_array * 255).astype(np.uint8)
    
    # Create a PIL Image from the numpy array
    img_array = img_array.squeeze()[:,:,save_indices]  # Remove single-dimensional entries
    img_array = rescale(img_array)*255
    img_array = img_array.astype(np.uint8)
    img = Image.fromarray(img_array)
    
    # Generate a unique filename using timestamp
    save_name = os.path.basename(save_path).split('.')[0]
    _save_path = os.path.dirname(save_path) + f'/{save_name}_batch{i}_rgb.png'
       
        
    # Save the image
    img.save(_save_path)
    print(f"Image saved to {_save_path}")
       

def rescale(img, oldMin=None, oldMax=None):
                 
    if oldMin is None:
        oldMin = np.min(img)
    if oldMax is None:
        oldMax = np.max(img)

    oldRange = oldMax - oldMin
    img      = (img - oldMin) / oldRange
    return img
def save_img_from_list(tesnor_list,save_path,batch_index,normalize=True):
    rgb_mean = np.array([0.11240702673562387, 0.11260086309849643, 0.12167008656928939])
    rgb_std = np.array([0.09272561522737964, 0.07127158034556433, 0.07115266533745078])
    sar_mean = np.array([0.5314725213629343, 0.42714193033666087])
    sar_std =   np.array([0.17917465947554354, 0.15669566073242783])
    batch_num = tesnor_list[0].shape[0]
    if batch_index >= batch_num or batch_index < 0:
        i = random.randint(0, batch_num - 1)
    else:
        i = batch_index

    np_imgs=[]
    for t_img in tesnor_list:
        img_arrays = t_img.detach().cpu().numpy()
        if len(img_arrays.shape) !=4:
            img_arrays = np.expand_dims(img_arrays, axis=0)
        img_array = img_arrays[i]
        # Transpose the array from (C, H, W) to (H, W, C)
        img_array = np.transpose(img_array, (1, 2, 0))
        if img_array.shape[2] == 2:
            mean = sar_mean
            std = sar_std
        elif img_array.shape[2] == 3:
            mean = rgb_mean
            std = rgb_std
        if normalize:
            img_array = (img_array * std) + mean
        img_array = np.clip(img_array, 0, 1)
        np_imgs.append(img_array)
    num_view=len(np_imgs)
    i=0
    plt.figure(figsize=(30,5))
    for np_img in np_imgs:
        if np_img.shape[2] ==2:
            vv = np_img[...,0]
            vh = np_img[...,1]
            vv_vh = (vv + vh)/2.0
            vis_sar = np.concatenate([vv[:, :, np.newaxis], vh[:, :, np.newaxis], vv_vh[:, :, np.newaxis]], axis=2)
            plt.subplot(1,num_view,i+1)
            plt.imshow(rescale(vis_sar))
            plt.title('S1 SAR(VV+VH+VV_VH)')
            i+=1
        else:
            plt.subplot(1,num_view,i+1)
            i+=1
            plt.imshow(rescale(np_img))
            plt.title('S2 RGB')

    save_name = os.path.basename(save_path).split('.')[0]
    _save_path = os.path.dirname(save_path) + f'/{save_name}_batch{i}.png'
    plt.savefig(_save_path)


def save_img_from_list2(opts,sars,preds_list,save_path,batch_index,normalize=True):
    rgb_mean = np.array([0.11240702673562387, 0.11260086309849643, 0.12167008656928939])
    rgb_std = np.array([0.09272561522737964, 0.07127158034556433, 0.07115266533745078])
    sar_mean = np.array([0.5314725213629343, 0.42714193033666087])
    sar_std =   np.array([0.17917465947554354, 0.15669566073242783])
    batch_num = preds_list[0].shape[0]
    if batch_index >= batch_num or batch_index < 0:
        i = random.randint(0, batch_num - 1)
    else:
        i = batch_index

    np_imgs=[]
    num_view = len(opts)
    view_list = [(opts[i],sars[i],preds_list[2*i],preds_list[2*i+1]) for i in range(num_view)]                
   
    for view in view_list:
        for t_img in view:
            img_arrays = t_img.detach().cpu().numpy()
            if len(img_arrays.shape) !=4:
                img_arrays = np.expand_dims(img_arrays, axis=0)
            img_array = img_arrays[i]
            # Transpose the array from (C, H, W) to (H, W, C)
            img_array = np.transpose(img_array, (1, 2, 0))
            if img_array.shape[2] == 2:
                mean = sar_mean
                std = sar_std
            elif img_array.shape[2] == 3:
                mean = rgb_mean
                std = rgb_std
            if normalize:
                img_array = (img_array * std) + mean
            img_array = np.clip(img_array, 0, 1)
            np_imgs.append(img_array)
    num_col = len(np_imgs)//num_view
    i=0
    plt.figure(figsize=(30,10))
    for np_img in np_imgs:
        if np_img.shape[2] ==2:
            vv = np_img[...,0]
            vh = np_img[...,1]
            vv_vh = (vv + vh)/2.0
            vis_sar = np.concatenate([vv[:, :, np.newaxis], vh[:, :, np.newaxis], vv_vh[:, :, np.newaxis]], axis=2)
            plt.subplot(num_view,num_col,i+1)
            plt.imshow(rescale(vis_sar))
            plt.title('S1 SAR(VV+VH+VV_VH)')
            i+=1
        else:
            plt.subplot(num_view,num_col,i+1)
            i+=1
            plt.imshow(rescale(np_img))
            plt.title('S2 RGB')

    save_name = os.path.basename(save_path).split('.')[0]
    _save_path = os.path.dirname(save_path) + f'/{save_name}_batch{ batch_index}.png'
    plt.savefig(_save_path)
        
