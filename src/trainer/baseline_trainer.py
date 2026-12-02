"""Pretrain the optical MAE and multimodal MultiMAE reconstruction baselines."""

import logging
from pathlib import Path

from PIL import Image

from jmc.datasets.sen12ms_dataset import SEN12MSDatasetNN, s2_mean, s2_std
from jmc.models.mae import mae_vit_base_patch16, mae_vit_small_patch16
from jmc.models.multimae import multimae_vit_base, multimae_vit_small
from jmc.utils import load_weights, save_img_from_list2
from .base_trainer import BaseTrainer


class BaselineTrainer(BaseTrainer):
    def build_model(self):
        builders = {
            "mae-small": mae_vit_small_patch16,
            "mae-base": mae_vit_base_patch16,
            "multimae-small": multimae_vit_small,
            "multimae-base": multimae_vit_base,
        }
        model = builders[self.cfg.arch](in_chans=self.cfg.in_chans, norm_pix_loss=self.cfg.arch.startswith("multimae"))
        if self.cfg.pretrained_weights:
            result = load_weights(model, self.cfg.pretrained_weights, checkpoint_key=("model", "student"))
            logging.info("Loaded %s weights: %s", self.cfg.arch, result)
        return model

    def build_dataloader(self):
        dataset = SEN12MSDatasetNN(self.cfg.data_dir, num_views=1, use_filtered_target=False)
        loader, sampler = self.env.make_dataloader(
            dataset, self.cfg.batch_size_per_gpu, num_workers=self.cfg.num_workers, drop_last=True,
        )
        return dataset, loader, sampler

    def build_val_dataloader(self):
        return super().build_val_dataloader()

    def validation(self, **kwargs):
        return super().validation(**kwargs)

    def forward_step(self, batch, global_it, amp_ctx):
        sars, opts, _, _ = batch
        opts = [opts[0].to(self.device, non_blocking=True)]
        visualize = self.env.is_main_process and global_it % self.cfg.recon_interval == 0
        options = dict(mask_ratio=self.cfg.mask_ratio, return_output=visualize)
        save_path = Path(self.recon_dir) / f"{global_it:05}.png"
        if self.cfg.arch.startswith("multimae"):
            sars = [sars[0].to(self.device, non_blocking=True)]
            with amp_ctx:
                result = self.model(opts, sars, **options)
            losses, predictions = result if visualize else (result, None)
            if visualize:
                save_img_from_list2(opts, sars, predictions, str(save_path), batch_index=-1)
            loss = sum(losses.values())
        else:
            with amp_ctx:
                loss, predictions, _ = self.model(opts[0], **options)
            if visualize:
                image = predictions[0][0].detach().float().cpu().permute(1, 2, 0)
                image = image * image.new_tensor(s2_std) + image.new_tensor(s2_mean)
                Image.fromarray((image.clamp(0, 1).numpy() * 255).astype("uint8")).save(save_path)
            losses = {"opt_recon_loss": loss}
        metrics = {name: self.env.all_reduce(value.detach()).item() for name, value in losses.items()}
        return loss, {**metrics, "total_loss": sum(metrics.values())}
