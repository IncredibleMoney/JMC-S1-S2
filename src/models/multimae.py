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
"""MultiMAE baseline from the JMC experiments."""

from functools import partial
import random

import torch
from torch import nn

from jmc.utils import get_2d_sincos_pos_embed_tensor, trunc_normal_
from .jmc import ReconstructionDecoder
from .vision_transformer import Block, PatchEmbed


class MultiMAE(nn.Module):
    """ Masked Autoencoder with VisionTransformer backbone
    """

    def __init__(self, mode = 'student',img_size=224, patch_size=16, in_chans=[3, 2],
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, modality_num=2,
                 mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, norm_pix_loss=False,**kwargs):
        super().__init__()

        assert mode in ['student', 'finetune']
        self.in_chans = in_chans
        self.global_cls_token_num = 1
        self.mode = mode
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) * (img_size // patch_size)

        self.patch_embeds = nn.ModuleList([self._create_tokenizer(img_size, patch_size, in_chans[i], embed_dim)   for i in range(modality_num)])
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

        self.norm_pix_loss = norm_pix_loss

        self.initialize_weights()

    def initialize_weights(self):

        trunc_normal_(self.global_cls_token, std=.02)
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
        tokenizer = nn.Sequential(patch_embed, proj)
        return tokenizer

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

    def random_masking_mm(self,opt,sar, mask_ratio):
        x = opt
        num_modalities = 2
        total_mask_ratio = mask_ratio
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - total_mask_ratio))
        opt_len_keep_ratio = random.uniform(0.5, 0.6)
        opt_len_keep = int(len_keep * opt_len_keep_ratio)
        sar_len_keep = len_keep - opt_len_keep

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep_opt = ids_shuffle[:, :opt_len_keep]
        ids_keep_sar = ids_shuffle[:, opt_len_keep:opt_len_keep+sar_len_keep]

        opt_masked = torch.gather(opt, dim=1, index=ids_keep_opt.unsqueeze(-1).repeat(1, 1, D))
        sar_masked = torch.gather(sar, dim=1, index=ids_keep_sar.unsqueeze(-1).repeat(1, 1, D))
        opt_mask = torch.ones([N, L], device=x.device)
        sar_mask = torch.ones([N, L], device=x.device)
        opt_mask[:, :opt_len_keep] = 0
        sar_mask[:, opt_len_keep:opt_len_keep+sar_len_keep] = 0
        opt_mask = torch.gather(opt_mask, dim=1, index=ids_restore)
        sar_mask = torch.gather(sar_mask, dim=1, index=ids_restore)

        return opt_masked, opt_mask, sar_masked, sar_mask, ids_restore

    def forward_student_encoder_mm(self,opt,sar,mask_ratio):

        latents = []
        opt = self.patch_embeds[0](opt)
        sar = self.patch_embeds[1](sar)
        self.pos_embed = self.pos_embed.to(opt.device)
        opt = opt + self.pos_embed[None, 1:, :]
        sar = sar + self.pos_embed[None, 1:, :]
        opt, opt_mask, sar, sar_mask, ids_restore = self.random_masking_mm(opt, sar, mask_ratio)

        num_opt_token = opt.shape[1]
        num_sar_token = sar.shape[1]
        cls_token = self.global_cls_token + self.pos_embed[None, :1, :]
        cls_tokens = cls_token.expand(opt.shape[0], -1, -1)
        opt = torch.cat((cls_tokens, opt), dim=1)

        x = torch.cat((opt,sar),dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        opt_latent=torch.cat([x[:,0:self.global_cls_token_num,:],x[:,self.global_cls_token_num:num_opt_token+self.global_cls_token_num,:]],dim=1)
        latents.append(opt_latent)
        sar_latent=torch.cat([x[:,0:self.global_cls_token_num,:],x[:,num_opt_token+self.global_cls_token_num:,:]],dim=1)
        latents.append(sar_latent)
        return latents, opt_mask, sar_mask, ids_restore

    def forward_multi_modality_decoder(self, latents, ids_restore):
        decoder_outputs = []
        opt_latent = latents[0]
        sar_latent = latents[1]
        decoder_outputs.append(self.opt_decoder(opt_latent,ids_restore=ids_restore))
        decoder_outputs.append(self.sar_decoder(sar_latent,ids_restore=ids_restore))
        return decoder_outputs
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

    def forward_student(self, opts,sars, mask_ratio=0.75,return_output=False):

        latents1, opt_mask1, sar_mask1, ids_restore1 = self.forward_student_encoder_mm(opts[0],sars[0],mask_ratio)

        decoder_outputs1 = self.forward_multi_modality_decoder(latents1, ids_restore1)

        opt_recon_loss1 = self.forward_loss_reconstruction(opts[0], decoder_outputs1[0], opt_mask1)
        sar_recon_loss1 = self.forward_loss_reconstruction(sars[0], decoder_outputs1[1], sar_mask1)
        opt_recon_loss  = opt_recon_loss1
        sar_recon_loss  = sar_recon_loss1
        loss = {
                'opt_recon_loss': opt_recon_loss,
                'sar_recon_loss': sar_recon_loss
                }

        if return_output:
            if self.norm_pix_loss:
                for i,(opt,sar)  in enumerate(zip(opts,sars)):
                    opt_ = self.patchify(opt)
                    sar_ = self.patchify(sar)
                    mean_opt = opt_.mean(dim=-1, keepdim=True)
                    var_opt = opt_.var(dim=-1, keepdim=True)
                    mean_sar = sar_.mean(dim=-1, keepdim=True)
                    var_sar = sar_.var(dim=-1, keepdim=True)

                    decoder_outputs1[0] = decoder_outputs1[0] * ((var_opt + 1.e-6) ** .5 )+ mean_opt
                    decoder_outputs1[1] = decoder_outputs1[1] * ((var_sar + 1.e-6) ** .5 ) + mean_sar

            recon_outputs=[]
            recon_outputs.append(self.unpatchify(decoder_outputs1[0],c=self.in_chans[0]))
            recon_outputs.append(self.unpatchify(decoder_outputs1[1],c=self.in_chans[1]))
        return ( loss) if not return_output else (loss, recon_outputs)

    def _forward_finetune(self,x,return_cls_token=False):
        x = self.patch_embeds[0](x)
        self.pos_embed = self.pos_embed.to(x.device)
        x = x + self.pos_embed[None, 1:, :]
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
        opt = self.patch_embeds[0](opt)
        sar = self.patch_embeds[1](sar)
        self.pos_embed = self.pos_embed.to(opt.device)
        opt = opt + self.pos_embed[None, 1:, :]
        sar = sar + self.pos_embed[None, 1:, :]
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

    def forward(self, img1, img2=None, mask_ratio=0.75, return_output=False,return_cls_token=True):
        if self.mode == 'student':
            return self.forward_student(img1,img2, mask_ratio, return_output)
        elif self.mode == 'finetune':
            return self.forward_finetune(img1,img2,return_cls_token=return_cls_token)
        else:
            raise Exception("not support forward method")


def multimae_vit_small(**kwargs):
    model = MultiMAE(
        patch_size=16, embed_dim=384, depth=12, num_heads=6,
        decoder_embed_dim=256, decoder_depth=4, decoder_num_heads=8,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def multimae_vit_base(**kwargs):
    model = MultiMAE(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, modality_num=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
