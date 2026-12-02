# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
# Modified by Qian Chen
# --------------------------------------------------------
# 结合mae和dino的单模态自监督学习框架

# modality_num=2, 支持光学影像和SAR影像的联合训练
# learnable_modality_embeding
# reconstruction decoder mlp predector
# decoder加入xattn
from functools import partial

import torch
import torch.nn as nn

from .vision_transformer import PatchEmbed, Block,Mlp
import numpy as np
from rscrom.utils import get_2d_sincos_pos_embed_tensor
import torch.distributed as dist
import torch.nn.functional as F
from .mae import MaskedAutoencoderViT
from .vision_transformer import DINOHead
from rscrom.utils import trunc_normal_
import random
# 跨模态注意力模块
class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class CrossAttnBlock(nn.Module):
    """
    更新一侧 token：  out = x + CrossAttn(LN(x), LN(kv))  ;  out = out + MLP(LN(out))
    """
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0, mlp_ratio=4.0):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.proj_drop = nn.Dropout(proj_drop)

        self.ln_mlp = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=proj_drop)

        # 可选：门控，防止噪声模态把对方带偏（训练更稳）
        self.gate = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_q, x_kv, attn_mask=None, key_padding_mask=None):
        q = self.ln_q(x_q)
        kv = self.ln_kv(x_kv)
        # cross-attention: Q来自x_q, K/V来自x_kv
        attn_out, _ = self.attn(q, kv, kv, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x_q + self.proj_drop(self.gate * attn_out)
        x = x + self.mlp(self.ln_mlp(x))
        return x

class XAttention(nn.Module):
    """
    双向更新：S1<-S2 和 S2<-S1
    """
    def __init__(self, dim, num_heads, **kwargs):
        super().__init__()
        self.xattn1 = CrossAttnBlock(dim, num_heads, **kwargs)
        self.xattn2 = CrossAttnBlock(dim, num_heads, **kwargs)

    def forward(self, query1, query2,context):
        x1 = self.xattn1(query1, context)
        x2 = self.xattn2(query2, context)
        return x1,x2



class HRConvTokenizer(nn.Module):
    """1024x1024 高分辨率影像 tokenizer: 5层卷积 stem，64x 空间下采样至 16x16 = 256 tokens"""
    def __init__(self, in_chans=3, embed_dim=384):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, 64, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.Conv2d(384, embed_dim, kernel_size=3, stride=2, padding=1),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.stem(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class JMC(nn.Module):

    def __init__(self, mode = 'student',img_size=224, patch_size=16, in_chans=[3, 2],
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, modality_num=2,
                 mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, norm_pix_loss=False,
                 use_hr_branch=False, hr_in_chans=3, **kwargs):
        super().__init__()

        # --------------------------------------------------------------------------
        assert mode in ['student','teacher','finetune']
        self.return_cls_token = False
        self.global_cls_token_num = 1
        self.mode = mode
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.in_chans = in_chans
        self.use_hr_branch = use_hr_branch
        self.num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.tokenizers = nn.ModuleList([self._create_tokenizer(img_size, patch_size, in_chans[i], embed_dim)   for i in range(modality_num)])

        if use_hr_branch:
            self.hr_tokenizer = HRConvTokenizer(in_chans=hr_in_chans, embed_dim=embed_dim)

        # 可学习分辨率/模态嵌入：让共享 Transformer 区分不同 GSD 源的 token
        self.modality_embeds = nn.ParameterList([
            nn.Parameter(torch.zeros(1, 1, embed_dim)) for _ in range(modality_num)
        ])
        if use_hr_branch:
            self.hr_modality_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.global_cls_token  = nn.Parameter(torch.zeros(1, self.global_cls_token_num, embed_dim))
        self.register_buffer('pos_embed',
    get_2d_sincos_pos_embed_tensor(embed_dim, int(self.num_patches ** .5), cls_token=True),
    persistent=False)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        
        self.norm = norm_layer(embed_dim)
     
        #  decoder specifics
        if mode =='student':
            self.opt_decoder = ReconstructionDecoder(
                embed_dim,
                decoder_embed_dim,
                decoder_depth,
                decoder_num_heads,
                patch_size,
                self.num_patches,
                in_chans[0],
                4,
                norm_layer
                )

            self.sar_decoder = ReconstructionDecoder(
                embed_dim,
                decoder_embed_dim,
                decoder_depth,
                decoder_num_heads,
                patch_size,
                self.num_patches,
                in_chans[1],
                4,
                norm_layer
                
            )

            if use_hr_branch:
                self.hr_decoder = ReconstructionDecoder(
                    embed_dim,
                    decoder_embed_dim,
                    decoder_depth,
                    decoder_num_heads,
                    patch_size,
                    self.num_patches,
                    hr_in_chans,
                    4,
                    norm_layer
                )

        self.norm_pix_loss = norm_pix_loss

        self.initialize_weights()

        # DINO projector 参数初始化在内部完成
        out_dim = kwargs.get('out_dim', 4096)
        self.projector = DINOHead(in_dim=embed_dim, out_dim=out_dim, use_bn=False, nlayers=3, hidden_dim=2048,norm_last_layer=True)

    def initialize_weights(self):
        
        trunc_normal_(self.global_cls_token, std=.02)
        for me in self.modality_embeds:
            trunc_normal_(me, std=.02)
        if hasattr(self, 'hr_modality_embed'):
            trunc_normal_(self.hr_modality_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def _create_tokenizer(self,img_size, patch_size, in_chans, embed_dim):
        patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        proj = nn.Linear(embed_dim, embed_dim)
        layer_norm = nn.LayerNorm(embed_dim)
        tokenizer = nn.Sequential(patch_embed, proj, layer_norm)
        return tokenizer
    

    def _create_gf_tokenizer(self, img_size, patch_size, in_chans, embed_dim):
        pass
    
    def patchify(self, imgs):
        """
        imgs: (N, C, H, W)
        x: (N, L, patch_size**2 *C)
        """
        c = imgs.shape[1]
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * c))
        return x

    def unpatchify(self, x, c=3):
        """
        x: (N, L, patch_size**2 *C)
        imgs: (N, c, H, W)
        """
        p = self.patch_size
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def random_masking_mm(self,opt,sar, mask_ratio):
        x = opt
        total_mask_ratio = mask_ratio
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - total_mask_ratio))
        # opt_len_keep_ratio = random.uniform(0.5, 0.6)
        opt_len_keep_ratio = 0.5
        opt_len_keep = int(len_keep * opt_len_keep_ratio)
        sar_len_keep = len_keep - opt_len_keep

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
        
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep_opt = ids_shuffle[:, :opt_len_keep]
        ids_keep_sar = ids_shuffle[:, opt_len_keep:opt_len_keep+sar_len_keep]


        opt_masked = torch.gather(opt, dim=1, index=ids_keep_opt.unsqueeze(-1).repeat(1, 1, D))
        sar_masked = torch.gather(sar, dim=1, index=ids_keep_sar.unsqueeze(-1).repeat(1, 1, D))
        # print(opt_masked.shape)
        # print(sar_masked.shape)
        # generate the binary mask: 0 is keep, 1 is remove
        opt_mask = torch.ones([N, L], device=x.device)
        sar_mask = torch.ones([N, L], device=x.device)
        opt_mask[:, :opt_len_keep] = 0
        sar_mask[:, opt_len_keep:opt_len_keep+sar_len_keep] = 0
        # unshuffle to get the binary mask
        opt_mask = torch.gather(opt_mask, dim=1, index=ids_restore)
        sar_mask = torch.gather(sar_mask, dim=1, index=ids_restore)

        return opt_masked, opt_mask, sar_masked, sar_mask, ids_restore
    
    def random_masking_3m(self, opt, sar, hr, mask_ratio):
        """三模态联合 masking：opt/sar/hr 共享同一组 shuffle 索引，各分 1/3 可见 token"""
        N, L, D = opt.shape
        len_keep = int(L * (1 - mask_ratio))
        per_mod = len_keep // 3
        opt_len_keep = per_mod
        sar_len_keep = per_mod
        hr_len_keep = len_keep - opt_len_keep - sar_len_keep

        noise = torch.rand(N, L, device=opt.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep_opt = ids_shuffle[:, :opt_len_keep]
        ids_keep_sar = ids_shuffle[:, opt_len_keep:opt_len_keep + sar_len_keep]
        ids_keep_hr = ids_shuffle[:, opt_len_keep + sar_len_keep:opt_len_keep + sar_len_keep + hr_len_keep]

        opt_masked = torch.gather(opt, dim=1, index=ids_keep_opt.unsqueeze(-1).repeat(1, 1, D))
        sar_masked = torch.gather(sar, dim=1, index=ids_keep_sar.unsqueeze(-1).repeat(1, 1, D))
        hr_masked = torch.gather(hr, dim=1, index=ids_keep_hr.unsqueeze(-1).repeat(1, 1, D))

        opt_mask = torch.ones([N, L], device=opt.device)
        sar_mask = torch.ones([N, L], device=opt.device)
        hr_mask = torch.ones([N, L], device=opt.device)
        opt_mask[:, :opt_len_keep] = 0
        sar_mask[:, opt_len_keep:opt_len_keep + sar_len_keep] = 0
        hr_mask[:, opt_len_keep + sar_len_keep:opt_len_keep + sar_len_keep + hr_len_keep] = 0
        opt_mask = torch.gather(opt_mask, dim=1, index=ids_restore)
        sar_mask = torch.gather(sar_mask, dim=1, index=ids_restore)
        hr_mask = torch.gather(hr_mask, dim=1, index=ids_restore)

        return opt_masked, opt_mask, sar_masked, sar_mask, hr_masked, hr_mask, ids_restore

    def forward_student_encoder_3m(self, opt, sar, hr, mask_ratio):
        """三模态 student 编码：opt(256) + sar(256) + hr(1024) → 共享 Transformer"""
        latents = []
        opt = self.tokenizers[0](opt)
        sar = self.tokenizers[1](sar)
        hr = self.hr_tokenizer(hr)
        self.pos_embed = self.pos_embed.to(opt.device)

        opt = opt + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        sar = sar + self.pos_embed[None, 1:, :] + self.modality_embeds[1]
        hr = hr + self.pos_embed[None, 1:, :] + self.hr_modality_embed

        opt, opt_mask, sar, sar_mask, hr, hr_mask, ids_restore = self.random_masking_3m(opt, sar, hr, mask_ratio)

        num_opt = opt.shape[1]
        num_sar = sar.shape[1]
        num_hr = hr.shape[1]

        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(opt.shape[0], -1, -1)

        x = torch.cat((cls_tokens, opt, sar, hr), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        c = self.global_cls_token_num
        fused_opt = x[:, c:c + num_opt, :]
        fused_sar = x[:, c + num_opt:c + num_opt + num_sar, :]
        fused_hr = x[:, c + num_opt + num_sar:, :]

        cls_part = x[:, 0:c, :]
        latents.append(torch.cat([cls_part, fused_opt], dim=1))
        latents.append(torch.cat([cls_part, fused_sar], dim=1))
        latents.append(torch.cat([cls_part, fused_hr], dim=1))

        return latents, opt_mask, sar_mask, hr_mask, ids_restore

    def forward_student_encoder(self,img,mask_ratio): 
        latents = []
        # Patch embedding
        img = self.tokenizers[0](img)
        # self.pos_embed = self.pos_embed.to(img.device)
        # Add positional embedding + resolution embedding
        img = img + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        # Masking: length -> length * mask_ratio
        img, mask, ids_restore = self.random_masking(img, mask_ratio)
        
        # Add cls token
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(img.shape[0], -1, -1)
        img = torch.cat((cls_tokens, img), dim=1)

        for blk in self.blocks:
            img = blk(img)
        img = self.norm(img)
        latents.append(img)

        # print(latents[0].shape)
        return latents, mask, ids_restore

    def forward_student_encoder_mm(self,opt,sar,mask_ratio):
        
        latents = []
        # Patch embedding
        opt = self.tokenizers[0](opt)
        sar = self.tokenizers[1](sar)
        self.pos_embed = self.pos_embed.to(opt.device)
        # Add positional embedding + resolution embedding
        opt = opt + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        sar = sar + self.pos_embed[None, 1:, :] + self.modality_embeds[1]
        # Masking: length -> length * mask_ratio (No Overlap) mask_ratio is the ratio for each modality
        opt, opt_mask, sar, sar_mask, ids_restore = self.random_masking_mm(opt, sar, mask_ratio)
        
        num_opt_token = opt.shape[1]
        num_sar_token = sar.shape[1]
        # print(opt.shape,sar.shape)
        # token_len = opt.shape[1]
        # Add optical cls token
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(opt.shape[0], -1, -1)
        opt = torch.cat((cls_tokens, opt), dim=1)
        
       
        x = torch.cat((opt,sar),dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

    
        
        # total_latent = x[:,self.global_cls_token_num:,:]
        # # # fusion
        # opt_query_tokens =x[:,self.global_cls_token_num:self.global_cls_token_num+num_opt_token,:]
        # sar_query_tokens = x[:,self.global_cls_token_num+num_opt_token:,:]
        
        # fused_opt_tokens,fused_sar_tokens = self.fusion(opt_query_tokens, sar_query_tokens, total_latent)
        # fused_sar_tokens = self.fusion(sar_query_tokens, total_latent)
        fused_opt_tokens = x[:,self.global_cls_token_num:self.global_cls_token_num+num_opt_token,:]
        fused_sar_tokens = x[:,self.global_cls_token_num+num_opt_token:,:]

        # split the latents of two modalities
        opt_latent=torch.cat([x[:,0:self.global_cls_token_num,:],fused_opt_tokens],dim=1)
        latents.append(opt_latent)
        sar_latent=torch.cat([x[:,0:self.global_cls_token_num,:],fused_sar_tokens],dim=1)
        latents.append(sar_latent)
        # print('latents shapes:',opt_latent.shape,sar_latent.shape)
        return latents, opt_mask, sar_mask, ids_restore

    def forward_teacher_encoder(self,img):
        latents = []
        # Patch embedding
        img = self.tokenizers[0](img)
       
        # self.pos_embed = self.pos_embed.to(img.device)
        # Add positional embedding + resolution embedding
        img = img + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
       
        # Add cls token
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(img.shape[0], -1, -1)
        img = torch.cat((cls_tokens, img), dim=1)

        for blk in self.blocks:
            img = blk(img)
        
        img = self.norm(img)
       
        latents.append(img)
       
        return latents
    
    def forward_teacher_encoder_mm(self,opt=None,sar=None):
        if opt is None and sar is None:
            raise ValueError("At least one modality input is required.")
        if opt is not None:
            batch_size = opt.shape[0]
        else:
            batch_size = sar.shape[0]
        latents = []
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(batch_size, -1, -1)
        x = cls_tokens
        if opt is not None:
            # Patch embedding
            opt = self.tokenizers[0](opt)
            opt = opt + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
            x = torch.cat((x, opt), dim=1)
        if sar is not None:
            sar = self.tokenizers[1](sar)
            sar = sar + self.pos_embed[None, 1:, :] + self.modality_embeds[1]
            x = torch.cat((x,sar),dim=1)
       
        # # Add sar cls token
        # sar_cls_token = self.sar_cls_token + self.pos_embed[None, :1, :]
        # sar_cls_tokens = sar_cls_token.expand(sar.shape[0], -1, -1)
        # sar = torch.cat((sar_cls_tokens, sar), dim=1)
        # concatenate two modalities for Transformer blocks
        
        for blk in self.blocks:
            x = blk(x)
            # sar = blk(sar)
        x = self.norm(x)
        # sar = self.norm(sar)
        # split the latents of two modalities
        # token_len = opt.shape[1]
        latents.append(x)
        # latents.append(sar)
        return latents
    
    def forward_teacher_encoder_hr(self, hr):
        """Teacher 对 HR 影像做下采样至 img_size 后，复用 opt_tokenizer 编码"""
        hr_down = F.interpolate(hr, size=self.img_size, mode='bicubic', align_corners=False)
        latents = []
        hr_down = self.tokenizers[0](hr_down)
        hr_down = hr_down + self.pos_embed[None, 1:, :] + self.hr_modality_embed
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(hr_down.shape[0], -1, -1)
        x = torch.cat((cls_tokens, hr_down), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        latents.append(x)
        return latents

    def forward_single_modality_decoder(self, latent, ids_restore):
        if isinstance(latent, list):
            latent = latent[0]
        decoder_output = self.opt_decoder(latent,ids_restore=ids_restore)
        return decoder_output

    def forward_multi_modality_decoder(self, latents, ids_restore):
        decoder_outputs = []
        opt_latent = latents[0]
        sar_latent = latents[1]
        # cross modality reconstruction: SAR→OPT, OPT→SAR
        decoder_outputs.append(self.opt_decoder(sar_latent, ids_restore=ids_restore))
        decoder_outputs.append(self.sar_decoder(opt_latent, ids_restore=ids_restore))
        # HR self-reconstruction: 用 HR 可见 token 重建下采样 HR（标准 MAE）
        # 跨模态语义由 DINO loss 承担，此处给 HRConvTokenizer 提供直接像素级梯度
        if self.use_hr_branch and len(latents) > 2:
            decoder_outputs.append(self.hr_decoder(latents[2], ids_restore=ids_restore))
        return decoder_outputs
    # 重建损失
    def forward_loss_reconstruction(self, input, pred, mask):
        """
        input: [N, C, H, W]
        pred: [N, L, p*p*C]
        mask: [N, L], 0 is keep, 1 is remove,
        """
        target = self.patchify(input)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6) ** .5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch

        loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return loss

    def forward_student(self, opts, sars, sars_target=None, hrs=None, mask_ratio=0.75, return_output=False):
        use_hr = self.use_hr_branch and hrs is not None

        if use_hr:
            latents1, opt_mask1, sar_mask1, hr_mask1, ids_restore1 = self.forward_student_encoder_3m(opts[0], sars[0], hrs[0], mask_ratio)
            latents2, opt_mask2, sar_mask2, hr_mask2, ids_restore2 = self.forward_student_encoder_3m(opts[1], sars[1], hrs[1], mask_ratio)
        else:
            latents1, opt_mask1, sar_mask1, ids_restore1 = self.forward_student_encoder_mm(opts[0], sars[0], mask_ratio)
            latents2, opt_mask2, sar_mask2, ids_restore2 = self.forward_student_encoder_mm(opts[1], sars[1], mask_ratio)

        cls_token = torch.cat((latents1[0][:, 0, :], latents2[0][:, 0, :]), dim=0)
        projected_cls = self.projector(cls_token)
        latent_cls = {'latent_cls': projected_cls}

        decoder_outputs1 = self.forward_multi_modality_decoder(latents1, ids_restore1)
        decoder_outputs2 = self.forward_multi_modality_decoder(latents2, ids_restore2)

        if sars_target is not None:
            _sars = sars_target
        else:
            _sars = sars

        sar2opt_recon_loss1 = self.forward_loss_reconstruction(opts[0], decoder_outputs1[0], opt_mask1)
        sar2opt_recon_loss2 = self.forward_loss_reconstruction(opts[1], decoder_outputs2[0], opt_mask2)
        opt2sar_recon_loss1 = self.forward_loss_reconstruction(_sars[0], decoder_outputs1[1], sar_mask1)
        opt2sar_recon_loss2 = self.forward_loss_reconstruction(_sars[1], decoder_outputs2[1], sar_mask2)

        opt_recon_loss = (sar2opt_recon_loss1 + sar2opt_recon_loss2) / 2.0
        sar_recon_loss = (opt2sar_recon_loss1 + opt2sar_recon_loss2) / 2.0
        loss = {
            'opt_recon_loss': opt_recon_loss,
            'sar_recon_loss': sar_recon_loss,
        }

        # HR 重建 loss：target 是 HR 的下采样版本 (1024→256)
        if use_hr:
            hr_down1 = F.interpolate(hrs[0], size=self.img_size, mode='bicubic', align_corners=False)
            hr_down2 = F.interpolate(hrs[1], size=self.img_size, mode='bicubic', align_corners=False)
            hr_recon_loss1 = self.forward_loss_reconstruction(hr_down1, decoder_outputs1[2], hr_mask1)
            hr_recon_loss2 = self.forward_loss_reconstruction(hr_down2, decoder_outputs2[2], hr_mask2)
            loss['hr_recon_loss'] = (hr_recon_loss1 + hr_recon_loss2) / 2.0

        if return_output:
            if self.norm_pix_loss:
                for i, (opt, sar) in enumerate(zip(opts, sars)):
                    opt_ = self.patchify(opt)
                    sar_ = self.patchify(sar)
                    mean_opt = opt_.mean(dim=-1, keepdim=True)
                    var_opt = opt_.var(dim=-1, keepdim=True)
                    mean_sar = sar_.mean(dim=-1, keepdim=True)
                    var_sar = sar_.var(dim=-1, keepdim=True)
                    if i == 0:
                        decoder_outputs1[0] = decoder_outputs1[0] * ((var_opt + 1.e-6) ** .5) + mean_opt
                        decoder_outputs1[1] = decoder_outputs1[1] * ((var_sar + 1.e-6) ** .5) + mean_sar
                    elif i == 1:
                        decoder_outputs2[0] = decoder_outputs2[0] * ((var_opt + 1.e-6) ** .5) + mean_opt
                        decoder_outputs2[1] = decoder_outputs2[1] * ((var_sar + 1.e-6) ** .5) + mean_sar
            recon_outputs = []
            recon_outputs.append(self.unpatchify(decoder_outputs1[0], c=self.in_chans[0]))
            recon_outputs.append(self.unpatchify(decoder_outputs1[1], c=self.in_chans[1]))
            recon_outputs.append(self.unpatchify(decoder_outputs2[0], c=self.in_chans[0]))
            recon_outputs.append(self.unpatchify(decoder_outputs2[1], c=self.in_chans[1]))

        return (latent_cls, loss) if not return_output else (latent_cls, loss, recon_outputs)
    
 
    def forward_teacher(self, opts, sars, hrs=None):
        opt_projected_cls = None
        sar_projected_cls = None
        hr_projected_cls = None
        if opts is not None:
            opt_latents1 = self.forward_teacher_encoder_mm(opts[0], sar=None)
            opt_latents2 = self.forward_teacher_encoder_mm(opts[1], sar=None)
            opt_cls_token = torch.cat((opt_latents1[0][:, 0, :], opt_latents2[0][:, 0, :]), dim=0)
            opt_projected_cls = self.projector(opt_cls_token)
        if sars is not None:
            sar_latents1 = self.forward_teacher_encoder_mm(opt=None, sar=sars[0])
            sar_latents2 = self.forward_teacher_encoder_mm(opt=None, sar=sars[1])
            sar_cls_token = torch.cat((sar_latents1[0][:, 0, :], sar_latents2[0][:, 0, :]), dim=0)
            sar_projected_cls = self.projector(sar_cls_token)
        if self.use_hr_branch and hrs is not None:
            hr_latents1 = self.forward_teacher_encoder_hr(hrs[0])
            hr_latents2 = self.forward_teacher_encoder_hr(hrs[1])
            hr_cls_token = torch.cat((hr_latents1[0][:, 0, :], hr_latents2[0][:, 0, :]), dim=0)
            hr_projected_cls = self.projector(hr_cls_token)
        latent_cls = {
            'opt_latent_cls': opt_projected_cls,
            'sar_latent_cls': sar_projected_cls,
            'hr_latent_cls': hr_projected_cls,
        }
        return latent_cls
    

    def _forward_finetune(self,x,return_cls_token=False):
        # Patch embedding
        x = self.tokenizers[0](x)
        self.pos_embed = self.pos_embed.to(x.device)
        # Add positional embedding + resolution embedding
        x = x + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        # Add cls token
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if return_cls_token:
            return x[:,0,:]
        
        return x
    
    def forward_finetune(self,opt,sar=None,return_cls_token=False):
        if sar is None:
            return self._forward_finetune(opt,return_cls_token=return_cls_token)
        # Patch embedding
        opt = self.tokenizers[0](opt)
        sar = self.tokenizers[1](sar)
        self.pos_embed = self.pos_embed.to(opt.device)
        # Add positional embedding + resolution embedding
        opt = opt + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        sar = sar + self.pos_embed[None, 1:, :] + self.modality_embeds[1]
        # Add optical cls token
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(opt.shape[0], -1, -1)
        x = torch.cat((cls_tokens, opt), dim=1)
        x = torch.cat((x,sar),dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if return_cls_token:
            return x[:,0,:]
        return x

    
    def forward(self, imgs1, imgs2=None, imgs2_t=None, imgs_hr=None,
                mask_ratio=0.75, return_output=False, return_cls_token=False):
        if self.mode == 'student':
            return self.forward_student(imgs1, imgs2, sars_target=imgs2_t, hrs=imgs_hr,
                                        mask_ratio=mask_ratio, return_output=return_output)
        elif self.mode == 'teacher':
            return self.forward_teacher(imgs1, imgs2, hrs=imgs_hr)
        elif self.mode == 'finetune':
            return self.forward_finetune(imgs1, imgs2, return_cls_token=return_cls_token)
        else:
            raise Exception("not support forward method")
        
    def forward_features(self,img1,img2=None):
        # Patch embedding
        x = self.tokenizers[0](img1)
        self.pos_embed = self.pos_embed.to(x.device)
        # Add positional embedding + resolution embedding
        x = x + self.pos_embed[None, 1:, :] + self.modality_embeds[0]
        if img2 is not None:
            x2 = self.tokenizers[1](img2)
            x2 = x2 + self.pos_embed[None, 1:, :] + self.modality_embeds[1]
            x = torch.cat((x,x2),dim=1)
        
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x



class ReconstructionDecoder(nn.Module):
    def __init__(self, embed_dim, decoder_embed_dim, decoder_depth, decoder_num_heads, patch_size,num_patches, in_chans, mlp_ratio=4., norm_layer=nn.LayerNorm):
        super().__init__()
        self.embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.modality_token = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.register_buffer('pos_embed',
    get_2d_sincos_pos_embed_tensor(decoder_embed_dim, int(num_patches ** .5), cls_token=True),
    persistent=False)

        self.blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])
        self.norm = norm_layer(decoder_embed_dim)
        self.pred = Mlp(in_features=decoder_embed_dim, hidden_features=int(decoder_embed_dim * 4.0), out_features=patch_size ** 2 * in_chans)
        # self.pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True)
        self.initialize_weights()
        
    def forward(self, x, ids_restore):
        # embed tokens
        x = self.embed(x)
        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token
        # add pos embed
        # self.pos_embed = self.pos_embed.to(x.device)
        x = x + self.pos_embed
        modality_embed = self.modality_token.repeat(x.shape[0], 1, 1)
        x = x + modality_embed
        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # predictor projection
        x = self.pred(x)
        # remove cls token
        x = x[:, 1:, :]
        return x
    
    def initialize_weights(self):
        # initialization
        # initialize (and freeze) pos_embed by sin-cos embedding
        # decoder_pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1],
        #                                             int(self.num_patches ** .5), cls_token=True)
        # self.pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        torch.nn.init.normal_(self.mask_token, std=.02)

    def to(self, device):
        # 调用父类的to方法，确保模块和参数正确移动
        super().to(device)
        self.pos_embed = self.pos_embed.to(device)
        # 例如，打印移动信息
        return self

class MultiModalityReconstructionDecoder(nn.Module):
    def __init__(self, modality_num, embed_dim, decoder_embed_dim, decoder_depth, decoder_num_heads, patch_size,num_patches, in_chans, mlp_ratio=4., norm_layer=nn.LayerNorm):
        super().__init__()
        
        
        
        self.decoders = nn.ModuleList()
        for _ in range(modality_num):
            decoder = ReconstructionDecoder(
                embed_dim,
                decoder_embed_dim,
                decoder_depth,
                decoder_num_heads,
                patch_size,
                num_patches,
                in_chans,
                mlp_ratio,
                norm_layer
            )
            self.decoders.append(decoder)

    def forward(self, latents, ids_restore):
        outputs = []
        for i, decoder in enumerate(self.decoders):
            output = decoder(latents[i+1], ids_restore)
            outputs.append(output)
        return outputs

class DINOLoss(nn.Module):
    def __init__(self, out_dim,  warmup_teacher_temp, teacher_temp,
                 warmup_teacher_temp_epochs, nepochs, student_temp=0.1,
                 center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
        # we apply a warm up for the teacher temperature because
        # a too high temperature makes the training instable at the beginning
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp,
                        teacher_temp, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
        ))
        # self.loss_weight = torch.nn.Parameter(torch.ones(1) * 0.9)


    def forward(self, student_output, teacher_output, epoch):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(2, dim=0)
        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[epoch]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2, dim=0)
        
        total_loss = 0
        n_loss = 0
        for i,stu_out in enumerate(student_out):
            for j,tea_out in enumerate(teacher_out):
                if i == j:
                    continue
                loss = torch.sum(-tea_out * F.log_softmax(stu_out, dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss += 1
        total_loss /= n_loss
        # total_loss = total_loss * torch.sigmoid(self.loss_weight)
        
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """
        Update center used for teacher output.
        """
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        dist.all_reduce(batch_center)
        batch_center = batch_center / (len(teacher_output) * dist.get_world_size())

        # ema update
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)    


def jmc_vit_tiny(**kwargs):
    model = JMC(
        patch_size=16, embed_dim=192, depth=12, num_heads=3,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def jmc_vit_small(**kwargs):
    model = JMC(
        patch_size=16, embed_dim=384, depth=12, num_heads=6,
        decoder_embed_dim=256, decoder_depth=2, decoder_num_heads=8,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def jmc_vit_base(**kwargs):
    model = JMC(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def jmc_vit_large(**kwargs):
    model = JMC(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def jmc_vit_huge(**kwargs):
    model = JMC(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model




   