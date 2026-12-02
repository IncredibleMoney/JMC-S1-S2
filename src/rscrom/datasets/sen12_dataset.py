from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode
from PIL import Image
import math
s1_mean = [0.5]
s1_std = [0.5]
s2_mean = [0.5, 0.5, 0.5]
s2_std = [0.5, 0.5, 0.5]


class RandomGaussianBlur(nn.Module):
    def __init__(self, p=1.0, kernel_size=23, sigma=(0.1, 2.0)):
        super().__init__()
        self.p = float(p)
        self.kernel_size = int(kernel_size)
        self.sigma = sigma

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.p:
            return img
        sigma = float(torch.empty(1).uniform_(self.sigma[0], self.sigma[1]))
        return F.gaussian_blur(img, kernel_size=[self.kernel_size, self.kernel_size], sigma=[sigma, sigma])


class RandomSolarization(nn.Module):
    def __init__(self, p=0.0, threshold_ratio=0.5):
        super().__init__()
        self.p = float(p)
        self.threshold_ratio = float(threshold_ratio)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.p:
            return img
        maxv = float(torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).abs().max().clamp(min=1e-6))
        thr = self.threshold_ratio * maxv
        return torch.where(img <= thr, img, maxv - img)


class DataAugRSCROM(object):
    def __init__(self,
                 global_crops_scale=(0.4, 1.0),
                 out_size=224,
                 num_views=2,
                 s2_mean=None, s2_std=None,
                 s1_mean=None, s1_std=None,
                 enable_rot90=False,
                 max_rotate_deg=45):
        self.scale = global_crops_scale
        self.size = int(out_size)
        self.num_views = num_views

        self.enable_rot90 = bool(enable_rot90)
        self.max_rotate_deg = float(max_rotate_deg)

        self.color_jitter = T.Compose([
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
            T.RandomGrayscale(p=0.1),
        ])

        self.gauss_blur = RandomGaussianBlur(p=0.3, kernel_size=5, sigma=(0.1, 1.0))

        self.norm_s2 = T.Normalize(mean=s2_mean, std=s2_std) if (s2_mean is not None and s2_std is not None) else None
        self.norm_s1 = T.Normalize(mean=s1_mean, std=s1_std) if (s1_mean is not None and s1_std is not None) else None

        self.flip_p = 0.5
        self.ratio = (3/4, 4/3)

    @staticmethod
    def _np_to_tensor(x: np.ndarray) -> torch.Tensor:
        assert isinstance(x, np.ndarray) and x.ndim == 3, \
            f"expect HWC ndarray, got {type(x)} with shape {getattr(x, 'shape', None)}"
        if x.dtype != np.float32:
            x = x.astype(np.float32, copy=False)
        t = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        return t

    def _sample_geom_params(self, ref_img_t: torch.Tensor):
        i, j, h, w = T.RandomResizedCrop.get_params(ref_img_t,
                                                    scale=self.scale,
                                                    ratio=self.ratio)
        do_vflip = bool(torch.rand(()) < self.flip_p)
        do_hflip = bool(torch.rand(()) < self.flip_p)

        if self.enable_rot90:
            k90 = int(torch.randint(0, 4, (1,)).item())
        else:
            k90 = 0

        if self.max_rotate_deg > 0:
            angle = float(torch.empty(1).uniform_(-self.max_rotate_deg,
                                                  self.max_rotate_deg))
        else:
            angle = 0.0

        do_flip = [do_vflip, do_hflip]
        return i, j, h, w, do_flip, k90, angle

    def _apply_geom(self,
                    img_t: torch.Tensor,
                    i, j, h, w,
                    do_flip,
                    k90: int,
                    angle: float,
                    interpolation: InterpolationMode):
        img_h = img_t.shape[1]
        img_w = img_t.shape[2]

        out = F.resized_crop(img_t, i, j, h, w,
                             (img_h, img_w),
                             interpolation=interpolation)

        if do_flip[0]:
            out = F.vflip(out)
        if do_flip[1]:
            out = F.hflip(out)

        if k90 % 4 != 0:
            out = torch.rot90(out, k=k90, dims=[1, 2])

        if abs(angle) > 1e-3:
            out = F.rotate(out,
                           angle=angle,
                           interpolation=interpolation,
                           expand=True)
            if angle < 0:
                angle = 90 + angle
            ci = img_h / 2 * (math.sin(angle / 180 * math.pi) + math.cos(angle / 180 * math.pi) - math.sqrt(2) / 2)
            cj = img_w / 2 * (math.sin(angle / 180 * math.pi) + math.cos(angle / 180 * math.pi) - math.sqrt(2) / 2)
            cw = img_w / math.sqrt(2)
            ch = img_h / math.sqrt(2)
            out = F.resized_crop(out, int(ci), int(cj), int(ch), int(cw),
                                 (self.size, self.size),
                                 interpolation=interpolation)
        else:
            out = F.resized_crop(out, 0, 0, img_h, img_w,
                                 (self.size, self.size),
                                 interpolation=interpolation)

        return out

    def __call__(self, s1_np: np.ndarray, s2_np: np.ndarray):
        """
        s1_np: numpy(H,W,1) float32, in [0,1]
        s2_np: numpy(H,W,3) float32, in [0,1]
        """
        s1 = self._np_to_tensor(s1_np)  # [1,H,W]
        s2 = self._np_to_tensor(s2_np)  # [3,H,W]

        i1, j1, h1, w1, flip1, k901, angle1 = self._sample_geom_params(s2)
        opt1 = self._apply_geom(s2, i1, j1, h1, w1,
                                flip1, k901, angle1,
                                InterpolationMode.BILINEAR)
        sar1 = self._apply_geom(s1, i1, j1, h1, w1,
                                flip1, k901, angle1,
                                InterpolationMode.BILINEAR)

        opt1 = self.color_jitter(opt1)
        opt1 = self.gauss_blur(opt1)
        sar1 = self.gauss_blur(sar1)

        if self.norm_s2 is not None:
            opt1 = self.norm_s2(opt1)
        if self.norm_s1 is not None:
            sar1 = self.norm_s1(sar1)

        aug_opts = [opt1]
        aug_sars = [sar1]

        if self.num_views == 2:
            i2, j2, h2, w2, flip2, k902, angle2 = self._sample_geom_params(s2)
            opt2 = self._apply_geom(s2, i2, j2, h2, w2,
                                    flip2, k902, angle2,
                                    InterpolationMode.BILINEAR)
            sar2 = self._apply_geom(s1, i2, j2, h2, w2,
                                    flip2, k902, angle2,
                                    InterpolationMode.BILINEAR)

            opt2 = self.color_jitter(opt2)
            opt2 = self.gauss_blur(opt2)
            sar2 = self.gauss_blur(sar2)

            if self.norm_s2 is not None:
                opt2 = self.norm_s2(opt2)
            if self.norm_s1 is not None:
                sar2 = self.norm_s1(sar2)

            aug_opts.append(opt2)
            aug_sars.append(sar2)

        return aug_sars, aug_opts


class SEN12DatasetNN(Dataset):
    def __init__(self, base_dir, transform=None, num_views=2):
        super(SEN12DatasetNN, self).__init__()
        self.base_dir = base_dir
        self.transform = transform if transform is not None else DataAugRSCROM(
            global_crops_scale=(0.4, 1.0),
            num_views=num_views,
            s1_mean=s1_mean,
            s1_std=s1_std,
            s2_mean=s2_mean,
            s2_std=s2_std
        )
        if transform == 'NoAug':
            self.transform = None

        self.seasons = ['ROIs1158_spring', 'ROIs1868_summer', 'ROIs1970_fall', 'ROIs2017_winter']

        self.pairs = []
        for season_id, season in enumerate(self.seasons):
            season_dir = Path(base_dir) / season
            if not season_dir.is_dir():
                raise FileNotFoundError(f"Missing SEN1-2 season directory: {season_dir}")
            sar_paths = self._index_sensor(season_dir, 's1')
            opt_paths = self._index_sensor(season_dir, 's2')
            for sensor, missing in (('s1', opt_paths.keys() - sar_paths.keys()),
                                    ('s2', sar_paths.keys() - opt_paths.keys())):
                if missing:
                    raise ValueError(
                        f"{season}: {len(missing)} patches lack a {sensor} image "
                        f"(first missing site and patch: {min(missing)})"
                    )
            self.pairs.extend(
                (sar_paths[key], opt_paths[key], season_id) for key in sorted(opt_paths)
            )
        if not self.pairs:
            raise ValueError(f"No paired PNG images found under {base_dir}")

    @staticmethod
    def _index_sensor(season_dir, sensor):
        paths = {}
        for path in season_dir.glob(f'{sensor}*/*.png'):
            site = path.parent.name[len(sensor):].lstrip('_')
            patch = path.stem.replace(f'_{sensor}_', '_', 1)
            key = (site, patch)
            if key in paths:
                raise ValueError(f"Duplicate {sensor} patch: {paths[key]} and {path}")
            paths[key] = path
        return paths

    def __getitem__(self, idx):
        sar_path, opt_path, season_id = self.pairs[idx]
        with Image.open(opt_path) as opt:
            s2_np = np.array(opt.convert('RGB'), dtype=np.float32) / 255.0
        with Image.open(sar_path) as sar:
            s1_np = np.array(sar.convert('L'), dtype=np.float32) / 255.0
        s1_np = s1_np[:, :, np.newaxis]  # (H,W,1)

        if self.transform:
            aug_s1, aug_s2 = self.transform(s1_np=s1_np, s2_np=s2_np)
            aug_s1 = [torch.clip(s, -1.0, 1.0) for s in aug_s1]
            aug_s2 = [torch.clip(s, -1.0, 1.0) for s in aug_s2]
            aug_s1_target = aug_s1
            return aug_s1, aug_s2, aug_s1_target, season_id

        s1_t = torch.from_numpy(s1_np.transpose(2, 0, 1))
        s2_t = torch.from_numpy(s2_np.transpose(2, 0, 1))
        return s1_t, s2_t, s1_t, season_id

    def __len__(self):
        return len(self.pairs)
