import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from typing import List, Tuple, Union



class MultiScaleNeck(nn.Module):
    """
    将单个ViT输出转换为多尺度特征
    """
    def __init__(
        self,
        backbone_channel: int,
        out_indices: List[int]=[0,1,2,3],
    ) -> None:
        super().__init__()
        self.backbone_channel = backbone_channel
        self.out_indices = out_indices
        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(self.backbone_channel, self.backbone_channel // 2, 2, 2),
            nn.BatchNorm2d(self.backbone_channel // 2),
            nn.GELU(),
            nn.ConvTranspose2d(
                self.backbone_channel // 2, self.backbone_channel // 4, 2, 2
            ),
        )
        self.fpn2 = nn.Sequential(
            nn.ConvTranspose2d(self.backbone_channel, self.backbone_channel // 2, 2, 2)
        )
        self.fpn3 = nn.Sequential(nn.Identity())
        self.fpn4 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, inputs) -> Tuple[torch.Tensor]:
        # 构建自顶向下的路径
        assert isinstance(inputs, torch.Tensor)
        outs = []
        outs.append(self.fpn1(inputs))# 4H 4W C/4
        outs.append(self.fpn2(inputs))# 2H 2W C/2
        outs.append(self.fpn3(inputs))# H W C
        outs.append(self.fpn4(inputs))# H/2 W/2 C
        outs = [outs[i] for i in self.out_indices]
    
        return tuple(outs)
    

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 dilation: int = 1,
                 norm_cfg: dict = None,
                 act_cfg: dict = None,
                 inplace: bool = False):
        super().__init__()
       
   
    
        if norm_cfg is None:
            norm_cfg = dict(type='BN')
        if act_cfg is None:
            act_cfg = dict(type='ReLU')

  
        self.conv =  nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
    
        if norm_cfg['type'] == 'BN':
            self.bn = nn.BatchNorm2d(out_channels)
    # 可以根据需要添加其他类型的归一化层

        if act_cfg['type'] == 'ReLU':
            self.act = nn.ReLU(inplace=inplace)
    
    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, 'bn'):
            x = self.bn(x)
        if hasattr(self, 'act'):
            x = self.act(x)
        return x


def resize(input_tensor: torch.Tensor,
           size: Union[Tuple[int, int], int] = None,
           scale_factor: float = None,
           mode: str = 'nearest',
           align_corners: bool = None,
           warning: bool = True) -> torch.Tensor:
    """
    对输入张量进行上采样/下采样的封装函数。
    """
    if warning:
        if size is not None and align_corners:
            input_h, input_w = tuple(int(x) for x in input_tensor.shape[2:])
            output_h, output_w = tuple(int(x) for x in size)
            if output_h > input_h or output_w > output_h:
                if ((output_h > 1 and output_w > 1 and input_h > 1
                     and input_w > 1) and (output_h - 1) % (input_h - 1)
                        and (output_w - 1) % (input_w - 1)):
                    warnings.warn(
                        f'When align_corners={align_corners}, '
                        'the output would more aligned if '
                        f'input size {(input_h, input_w)} is `x+1` and '
                        f'out size {(output_h, output_w)} is `nx+1`')
    return F.interpolate(input_tensor, size, scale_factor, mode, align_corners)
class PPM(nn.ModuleList):
    """
    PSPNet 中使用的池化金字塔模块 (PPM)。

    Args:
        pool_scales (tuple[int]): PPM 中使用的池化尺度。
        in_channels (int): 输入通道数。
        channels (int): 经过模块后、在 conv_seg 之前的通道数。
        norm_cfg (dict | None): 归一化层的配置。
        act_cfg (dict): 激活层的配置。
        align_corners (bool): F.interpolate 的 align_corners 参数。
    """

    def __init__(self, pool_scales: Tuple[int, ...], in_channels: int, channels: int,
                 norm_cfg: dict, act_cfg: dict, align_corners: bool):
        super().__init__()
        self.pool_scales = pool_scales
        self.align_corners = align_corners
        self.in_channels = in_channels
        self.channels = channels
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        for pool_scale in pool_scales:
            self.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_scale),
                    ConvBlock(
                        self.in_channels,
                        self.channels,
                        1,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg)))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """前向传播函数。"""
        ppm_outs = []
        for ppm in self:
            ppm_out = ppm(x)
            upsampled_ppm_out = resize(
                ppm_out,
                size=x.size()[2:],
                mode='bilinear',
                align_corners=self.align_corners)
            ppm_outs.append(upsampled_ppm_out)
        return ppm_outs

class UperNetHead(nn.Module):
    """
    UPerNet 的解码头

    Args:
        in_channels (list[int]): 来自骨干网络的每个阶段特征图的通道数列表。
            例如: [64, 128, 256, 512]
        in_index (list[int]): 使用的骨干网络特征的索引。
            例如: [0, 1, 2, 3]
        channels (int): 解码头内部处理的中间通道数。
        pool_scales (tuple[int]): PPM 模块中使用的池化尺度。
            默认: (1, 2, 3, 6)。
        num_classes (int): 分割的类别数。
        norm_cfg (dict): 归一化层的配置。
            默认: dict(type='BN')。
        act_cfg (dict): 激活层的配置。
            默认: dict(type='ReLU')。
        align_corners (bool): 上采样时 F.interpolate 的 align_corners 参数。
            默认: False。
        dropout_ratio (float): 在最终分类卷积之前的 dropout 比率。
            如果大于 0 则应用。默认: 0.1。
    """

    def __init__(self,
                 in_channels: List[int],
                 in_index: List[int],
                 channels: int,
                 num_classes: int,
                 pool_scales: Tuple[int, ...] = (1, 2, 3, 6),
                 norm_cfg: dict = None,
                 act_cfg: dict = None,
                 align_corners: bool = False,
                 dropout_ratio: float = 0.0,
                 upsample = 4):
        super().__init__()

        if norm_cfg is None:
            norm_cfg = dict(type='BN')
        if act_cfg is None:
            act_cfg = dict(type='ReLU')

        self.in_channels = in_channels
        self.in_index = in_index
        self.channels = channels
        self.align_corners = align_corners
        self.num_classes = num_classes
        self.upsample = upsample
        # ------------ PSP 模块 (处理最高层特征) ------------
        self.psp_modules = PPM(
            pool_scales,
            self.in_channels[-1],
            self.channels,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_corners=self.align_corners)
        
        self.bottleneck = ConvBlock(
            self.in_channels[-1] + len(pool_scales) * self.channels,
            self.channels,
            3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        # ------------ FPN 模块 (融合多层特征) ------------
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        # 遍历除最高层外的所有输入特征
        for i in range(len(self.in_channels) - 1):
            l_conv = ConvBlock(
                self.in_channels[i],
                self.channels,
                1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvBlock(
                self.channels,
                self.channels,
                3,
                padding=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        self.fpn_bottleneck = ConvBlock(
            len(self.in_channels) * self.channels,
            self.channels,
            3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
            
        # ------------ 分类头 ------------
        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None
            
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def psp_forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """PSP 模块的前向传播函数。"""
        x = inputs[-1]
        psp_outs = [x]
        psp_outs.extend(self.psp_modules(x))
        psp_outs = torch.cat(psp_outs, dim=1)
        output = self.bottleneck(psp_outs)
        return output

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播函数。

        Args:
            inputs (List[Tensor]): 来自骨干网络的多级特征图列表。
        """
        # 1. 选择指定的输入特征
        inputs = [inputs[i] for i in self.in_index]

        # 2. 构建横向连接 (laterals)
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        # 添加 PSP 模块处理后的最高层特征
        laterals.append(self.psp_forward(inputs))

        # 3. 构建自顶向下路径 (Top-down path)
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + resize(
                laterals[i],
                size=prev_shape,
                mode='bilinear',
                align_corners=self.align_corners)

        # 4. 构建输出
        fpn_outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels - 1)
        ]
        # 添加 PSP 特征
        fpn_outs.append(laterals[-1])

        # 5. 将所有 FPN 输出上采样到相同尺寸并拼接
        for i in range(used_backbone_levels - 1, 0, -1):
            fpn_outs[i] = resize(
                fpn_outs[i],
                size=fpn_outs[0].shape[2:],
                mode='bilinear',
                align_corners=self.align_corners)
        fpn_outs = torch.cat(fpn_outs, dim=1)

        # 6. 最终的特征融合和分类
        feats = self.fpn_bottleneck(fpn_outs)
        feats = self.conv_seg(feats)
        if self.dropout is not None:
            feats = self.dropout(feats)
        
        output =feats
        
        # 原始代码中有一个4倍的上采样，这里保留
        # 这个操作通常是为了将解码头的输出恢复到输入图像1/4的尺寸
        output = F.interpolate(output, scale_factor=self.upsample, mode='bilinear', align_corners=self.align_corners)
        
        return output