"""Load paired Sentinel-2 GeoTIFFs and DFC2020 label rasters."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


class DFC2020Dataset(Dataset):
    def __init__(self, root, train=False, img_size=224):
        import rasterio

        self.rasterio_open = rasterio.open
        self.train = train
        self.img_size = img_size
        root = Path(root)
        images = {p.stem: p for p in (root / "s2_filtered").glob("*.tif")}
        labels = {p.stem: p for p in (root / "dfc_filtered").glob("*.tif")}
        if not images or images.keys() != labels.keys():
            raise ValueError(f"Expected matching TIFF names in s2_filtered and dfc_filtered under {root}")
        self.pairs = [(images[key], labels[key]) for key in sorted(images)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, label_path = self.pairs[index]
        with self.rasterio_open(image_path) as image_file:
            rgb = image_file.read([4, 3, 2]).astype(np.float32)
        with self.rasterio_open(label_path) as label_file:
            labels = label_file.read(1).astype(np.int64)
        if rgb.shape[1:] != labels.shape:
            raise ValueError(f"Image and mask dimensions differ for {image_path.name}")
        rgb = np.nan_to_num(np.clip(rgb / 10000.0, 0, 1))
        lower, upper = np.percentile(rgb, [1, 99], axis=(1, 2), keepdims=True)
        rgb = np.clip(rgb, lower, upper).astype(np.float32)
        image = torch.from_numpy(rgb)
        target = torch.from_numpy(labels).unsqueeze(0)
        if self.train and torch.rand(()) < 0.5:
            image = F.hflip(image)
            target = F.hflip(target)
        size = (self.img_size, self.img_size)
        image = F.resize(image, size, antialias=True)
        image = F.normalize(image, [0.112407, 0.112601, 0.121670], [0.092726, 0.071272, 0.071153])
        target = F.resize(target, size, interpolation=InterpolationMode.NEAREST_EXACT)
        return image, target.squeeze(0)
