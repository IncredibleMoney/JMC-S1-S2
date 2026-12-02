"""SEN12MS paired RGB and VV/VH loading and augmentation."""

import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from .sen12ms_preprocessing import process_s1, process_s2


s1_mean = (0.5314725213629343, 0.42714193033666087)
s1_std = (0.17917465947554354, 0.15669566073242783)
s2_mean = (0.11240702673562387, 0.11260086309849643, 0.12167008656928939)
s2_std = (0.09272561522737964, 0.07127158034556433, 0.07115266533745078)


class RandomGaussianBlur(nn.Module):
    def __init__(self, p=1.0, kernel_size=23, sigma=(0.1, 2.0)):
        super().__init__()
        self.p = float(p)
        self.kernel_size = int(kernel_size)
        self.sigma = sigma

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: tensor [C,H,W], float
        if torch.rand(()) >= self.p:
            return img
        sigma = float(torch.empty(1).uniform_(self.sigma[0], self.sigma[1]))
        return F.gaussian_blur(img, kernel_size=[self.kernel_size, self.kernel_size], sigma=[sigma, sigma])


class DataAugSEN12MS(object):
    """
    适配 numpy(H,W,C) float32 的输入；输出 torch.Tensor(C,H,W)。
    先随机裁剪+resize，再随机翻转，再随机旋转。
    会返回：
      - opt_view1:   S2 的全局视图1
      - opt_view2:   S2 的全局视图2
      - sar_view1:   与 view1 对齐的 S1
      - sar_view2:   与 view2 对齐的 S1（如果不需要第二个SAR视图，可忽略）
    """
    def __init__(self,
                 global_crops_scale=(0.4, 1.0),
                 out_size=224,
                 num_views = 2,
                 s2_mean=None, s2_std=None,   # 可传 13 维 mean/std
                 s1_mean=None, s1_std=None,
                 enable_rot90=False,
                 max_rotate_deg=45):  # 可传 2 维 mean/std
        self.scale = global_crops_scale
        self.size = int(out_size)
        self.num_views = num_views

        self.enable_rot90 = bool(enable_rot90)
        self.max_rotate_deg = float(max_rotate_deg)
        # 颜色增强仅用于 S2（多光谱）
        self.color_jitter = T.Compose([
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
            T.RandomGrayscale(p=0.1),
        ])

        # 张量版的模糊/日晒
        
        self.gauss_blur = RandomGaussianBlur(p=0.3, kernel_size=5, sigma=(0.1, 1.0))
    

        # 归一化（如不需要可传 None）
        self.norm_s2 = T.Normalize(mean=s2_mean, std=s2_std) if (s2_mean is not None and s2_std is not None) else None
        self.norm_s1 = T.Normalize(mean=s1_mean, std=s1_std) if (s1_mean is not None and s1_std is not None) else None

        self.flip_p = 0.5
        self.ratio = (3/4, 4/3)

    @staticmethod
    def _np_to_tensor(x: np.ndarray) -> torch.Tensor:
        """numpy(H,W,C)->tensor(C,H,W)，确保float32"""
        assert isinstance(x, np.ndarray) and x.ndim == 3, f"expect HWC ndarray, got {type(x)} with shape {getattr(x,'shape',None)}"
        if x.dtype != np.float32:
            x = x.astype(np.float32, copy=False)
        t = torch.from_numpy(x).permute(2, 0, 1).contiguous()  # C,H,W
        return t

    def _sample_geom_params(self, ref_img_t: torch.Tensor):
        """
        采样：
          - RandomResizedCrop 的裁剪参数
          - 随机水平翻转
          - 随机 0/90/180/270 旋转（可关）
          - 小角度随机旋转（[-max_rotate_deg, max_rotate_deg]）
        """
        # 裁剪参数
        i, j, h, w = T.RandomResizedCrop.get_params(ref_img_t,
                                                    scale=self.scale,
                                                    ratio=self.ratio)
        # 随机水平翻转
        do_vflip = bool(torch.rand(()) < self.flip_p)
        do_hflip = bool(torch.rand(()) < self.flip_p)

        # 随机 90° 旋转（0,1,2,3 → 0,90,180,270）
        if self.enable_rot90:
            k90 = int(torch.randint(0, 4, (1,)).item())
        else:
            k90 = 0

        # 小角度随机旋转
        if self.max_rotate_deg > 0:
            angle = float(torch.empty(1).uniform_(-self.max_rotate_deg,
                                                  self.max_rotate_deg))
        else:
            angle = 0.0
        do_flip=[do_vflip,do_hflip]
        return i, j, h, w, do_flip, k90, angle

    def _apply_geom(self,
                    img_t: torch.Tensor,
                    i, j, h, w,
                    do_flip: bool,
                    k90: int,
                    angle: float,
                    interpolation: InterpolationMode):
        """
       
        """
        # 裁剪 + resize
        img_h = img_t.shape[1]
        img_w = img_t.shape[2]
        # print(f'Before geom transform: img_h={img_h}, img_w={img_w}')
        out = F.resized_crop(img_t, i, j, h, w,
                             (img_h, img_w),
                             interpolation=interpolation)
        # 水平翻转或者垂直翻转
        if do_flip[0]:
            out = F.vflip(out)
        if do_flip[1]:
            out = F.hflip(out)

        # 整 90° 旋转（用 rot90，不插值）
        if k90 % 4 != 0:
            out = torch.rot90(out, k=k90, dims=[1, 2])  # dims=[H,W]

        # 小角度旋转（插值）
        if abs(angle) > 1e-3:
            out = F.rotate(out,
                           angle=angle,
                           interpolation=interpolation,
                           expand=True)  # 保持大小不变
            # print(out.shape)
            if angle<0:
                angle  = 90 + angle
            i = img_h/2*(math.sin(angle/180*math.pi)+math.cos(angle/180*math.pi)-math.sqrt(2)/2)
            j = img_w/2*(math.sin(angle/180*math.pi)+math.cos(angle/180*math.pi)-math.sqrt(2)/2)
            w = img_w/math.sqrt(2)
            h = img_h/math.sqrt(2)
            out = F.resized_crop(out, int(i), int(j), int(h), int(w),
                                (self.size, self.size),
                                interpolation=interpolation)
        else:
            out = F.resized_crop(out, 0, 0, img_h, img_w,
                                (self.size, self.size),
                                interpolation=interpolation)


        return out

    def __call__(self, s1_np: np.ndarray, s2_np: np.ndarray,s1_target_np: np.ndarray=None):
        """
        s1_np: numpy(H,W,2)  float32（建议已是 dB 空间或你希望的空间）
        s2_np: numpy(H,W,13) float32（建议已/10000 到 [0,1]）
        """
        # 统一转 Tensor
        s1 = self._np_to_tensor(s1_np)  # [2,H,W]
        s2 = self._np_to_tensor(s2_np)  # [3,H,W]
        

        # ----- Global view 1（对 S1/S2 同步几何）-----
        i1, j1, h1, w1, flip1, k901, angle1 = self._sample_geom_params(s2)
        opt1 = self._apply_geom(s2, i1, j1, h1, w1,
                                flip1, k901, angle1,
                                InterpolationMode.BILINEAR)
        sar1 = self._apply_geom(s1, i1, j1, h1, w1,
                                flip1, k901, angle1,
                                InterpolationMode.BILINEAR)
        # S2 的颜色与模糊
        opt1 = self.color_jitter(opt1)
        opt1 = self.gauss_blur(opt1)
        # 对2波段SAR进行高斯模糊
        for c in range(sar1.shape[0]):
            sar1[c:c+1,:,:] = self.gauss_blur(sar1[c:c+1,:,:])
            
        

        if self.norm_s2 is not None:
            opt1 = self.norm_s2(opt1)
        if self.norm_s1 is not None:
            sar1 = self.norm_s1(sar1)

        aug_opts = [opt1]
        aug_sars = [sar1]
        if s1_target_np is not None:
            s1_target = self._np_to_tensor(s1_target_np)
            sar1_target = self._apply_geom(s1_target, i1, j1, h1, w1,
                                flip1, k901, angle1,
                                InterpolationMode.BILINEAR)
            if self.norm_s1 is not None:
                sar1_target = self.norm_s1(sar1_target)
            aug_sars_target=[sar1_target] if s1_target_np is not None else None
        if self.num_views ==2:
            # ----- Global view 2（独立采样几何，仍保持跨模态对齐）-----
            i2, j2, h2, w2, flip2, k902, angle2 = self._sample_geom_params(s2)
            opt2 = self._apply_geom(s2, i2, j2, h2, w2,
                                    flip2, k902, angle2,
                                    InterpolationMode.BILINEAR)
            sar2 = self._apply_geom(s1, i2, j2, h2, w2,
                                    flip2, k902, angle2,
                                    InterpolationMode.BILINEAR)

            opt2 = self.color_jitter(opt2)
            opt2 = self.gauss_blur(opt2)
            for c in range(sar2.shape[0]):
                sar2[c:c+1,:,:] = self.gauss_blur(sar2[c:c+1,:,:])
           
            # 可选：标准化（与训练前预处理保持一致）
            if self.norm_s2 is not None:
                opt2 = self.norm_s2(opt2)
            if self.norm_s1 is not None:
                sar2 = self.norm_s1(sar2)

            aug_opts.append(opt2)
            aug_sars.append(sar2)
            if s1_target_np is not None:
                sar2_target = self._apply_geom(s1_target, i2, j2, h2, w2,
                                    flip2, k902, angle2,
                                    InterpolationMode.BILINEAR)
                if self.norm_s1 is not None:
                    sar2_target = self.norm_s1(sar2_target)
                aug_sars_target.append(sar2_target)
        
        return (aug_sars, aug_opts,aug_sars_target) if s1_target_np is not None else (aug_sars, aug_opts)


class SEN12MSDatasetNN(Dataset):
    """Read the original processed layout or paired raw SEN12MS GeoTIFFs."""

    seasons = ("ROIs1158_spring", "ROIs1868_summer", "ROIs1970_fall", "ROIs2017_winter")
    patch_pattern = re.compile(r"^(ROIs\d+_\w+?)_(s[12])_(.+)$")

    def __init__(self, base_dir, num_views=2, transform=None, use_filtered_target=True):
        root = Path(base_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"SEN12MS root does not exist: {root}")
        self.transform = transform if transform is not None else DataAugSEN12MS(
            num_views=num_views, s1_mean=s1_mean, s1_std=s1_std, s2_mean=s2_mean, s2_std=s2_std,
        )
        self.use_filtered_target = use_filtered_target
        s1_dir, s2_dir = root / "processed_s1", root / "processed_s2"
        self.processed = s1_dir.exists() or s2_dir.exists()
        if self.processed:
            sar = self._index(s1_dir.glob("*.npy"), "s1")
            optical = self._index(s2_dir.glob("*.npy"), "s2")
        else:
            paths = list(root.rglob("*.tif"))
            sar = self._index(paths, "s1")
            optical = self._index(paths, "s2")
        if not optical:
            raise ValueError(f"No SEN12MS optical patches found under {root}")
        if sar.keys() != optical.keys():
            missing_sar = len(optical.keys() - sar.keys())
            missing_optical = len(sar.keys() - optical.keys())
            raise ValueError(f"Unpaired SEN12MS patches: {missing_sar} missing S1 and {missing_optical} missing S2")
        filtered_dir = root / "processed_s1_filtered"
        filtered = self._index(filtered_dir.glob("*.npy"), "s1") if self.processed and use_filtered_target else {}
        if self.processed and use_filtered_target and sar.keys() - filtered.keys():
            missing = min(sar.keys() - filtered.keys())
            raise ValueError(f"Missing filtered SAR target for {missing} in {filtered_dir}")
        self.pairs = [
            (sar[key], optical[key], filtered.get(key), self.seasons.index(key[0]))
            for key in sorted(optical)
        ]

    @classmethod
    def _index(cls, paths, modality):
        patches = {}
        for path in paths:
            match = cls.patch_pattern.fullmatch(path.stem)
            if not match:
                continue
            season, sensor, patch = match.groups()
            if season not in cls.seasons or sensor != modality:
                continue
            key = (season, patch.removesuffix("_processed").removesuffix("_filtered").removesuffix("_processed"))
            if key in patches:
                raise ValueError(f"Duplicate SEN12MS patch: {patches[key]} and {path}")
            patches[key] = path
        return patches

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        sar_path, optical_path, filtered_path, season = self.pairs[index]
        if self.processed:
            sar = np.load(sar_path, allow_pickle=False)
            optical = np.load(optical_path, allow_pickle=False)
            target = np.load(filtered_path, allow_pickle=False) if filtered_path else sar
        else:
            import rasterio

            with rasterio.open(sar_path) as image:
                sar_db = image.read([1, 2]).astype(np.float32)
            with rasterio.open(optical_path) as image:
                rgb = image.read([4, 3, 2]).astype(np.float32)
            sar = process_s1(sar_db)
            optical = process_s2(rgb)
            target = process_s1(sar_db, use_lee=True) if self.use_filtered_target else sar
        if (sar.ndim != 3 or sar.shape[-1] != 2 or target.shape != sar.shape
                or optical.shape != (*sar.shape[:2], 3)):
            raise ValueError(f"Expected aligned HWC RGB and VV/VH arrays for {sar_path.name}")
        sars, opts, targets = self.transform(s1_np=sar, s2_np=optical, s1_target_np=target)
        return ([x.clamp(-1, 1) for x in sars], [x.clamp(-1, 1) for x in opts],
                [x.clamp(-1, 1) for x in targets], season)
