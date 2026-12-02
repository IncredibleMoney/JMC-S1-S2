# JMC-S1/2: Joint Masked Autoencoding and Contrastive Learning for Multimodal Sentinel-1/2 Imagery

Official implementation of the JMC-S1/2 pixel-reconstruction model presented at IGARSS 2026.

Chen Qian, Tang Liu, Bingxian Wu, Yuxiang Lu, Ling Yao, and Chenghu Zhou

[Paper (IEEE DOI)](https://doi.org/10.1109/IGARSS60577.2026.11730307) · [Conference program](https://2026.ieeeigarss.org/view_paper.php?PaperNum=2201&SessionID=1735)

JMC-S1/2 learns representations from paired Sentinel-1 SAR and Sentinel-2 RGB patches. The student encodes masked views from both sensors and reconstructs masked pixels. An exponential moving average teacher processes optical views and provides cross-view supervision through a DINO-style alignment loss.

## Installation

For pretraining, use Linux, Python 3.10 or newer, and PyTorch 2.6 or newer with CUDA and NCCL. Install a matching pair of `torch` and `torchvision` for your GPU using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then run the following from the repository root.

```bash
python -m pip install -e .
python -m rscrom.pretrain --help
```

## Data

Download [SEN1-2](https://mediatum.ub.tum.de/1436631) and extract the paired PNG images. Point `--data-dir` to the directory that contains the four seasonal folders.

```text
SEN1-2/
├── ROIs1158_spring/
│   ├── s1_1/
│   │   └── ROIs1158_spring_s1_1_p1.png
│   └── s2_1/
│       └── ROIs1158_spring_s2_1_p1.png
├── ROIs1868_summer/
├── ROIs1970_fall/
└── ROIs2017_winter/
```

Each site and patch ID must have both an S1 and an S2 image. The loader reads S1 as one grayscale channel and S2 as three RGB channels. It creates two paired views of size 224 × 224 with shared spatial augmentations within each view and scales the input channels to the range `[-1, 1]`.

## Pretraining

This example launches JMC-Small on one GPU. For multiple GPUs on the same machine, set `--nproc-per-node` to the number of GPUs and adjust the per-GPU batch size. The trainer scales the learning rate with the global batch size using 256 as the reference.

```bash
torchrun --standalone --nproc-per-node=1 -m rscrom.pretrain \
  --data-dir /path/to/SEN1-2 \
  --output-root outputs \
  --arch jmc-small \
  --batch-size-per-gpu 16 \
  --epochs 100 \
  --mask-ratio 0.50
```

Use `--arch jmc-base` to train JMC-Base. Add `--resume /path/to/last_ckpt.pth` to continue a run. Each run saves its configuration, training log, and checkpoints under `--output-root`. The `model` and `teacher` entries in `last_ckpt.pth` hold the student and EMA teacher weights.

## Extracting features

This example loads a JMC-Small checkpoint created by the pretraining command and extracts a joint CLS embedding. Replace the placeholder tensors with co-registered, normalized S2 RGB and S1 SAR inputs at 224 × 224.

```python
import torch

from rscrom.models.jmc import jmc_vit_small
from rscrom.utils import load_weights

encoder = jmc_vit_small(mode="finetune", in_chans=[3, 1]).eval()
load_weights(encoder, "path/to/last_ckpt.pth", checkpoint_key="model")

optical = torch.zeros(1, 3, 224, 224)
sar = torch.zeros(1, 1, 224, 224)

with torch.inference_mode():
    features = encoder(optical, sar, return_cls_token=True)

print(features.shape)  # torch.Size([1, 384])
```

This repository provides the model, data loader, and pretraining code. Pretrained paper checkpoints, downstream evaluation recipes, and result tables are currently unavailable here.

## Citation

```bibtex
@inproceedings{qian2026jmcs12,
  title     = {{JMC-S1/2}: Joint Masked Autoencoding and Contrastive Learning for Multimodal {Sentinel-1/2} Imagery},
  author    = {Qian, Chen and Liu, Tang and Wu, Bingxian and Lu, Yuxiang and Yao, Ling and Zhou, Chenghu},
  booktitle = {IGARSS 2026 - 2026 IEEE International Geoscience and Remote Sensing Symposium},
  year      = {2026},
  pages     = {2041--2045},
  doi       = {10.1109/IGARSS60577.2026.11730307}
}
```

## Acknowledgments

The implementation builds on MAE, DINO, timm, and DeiT. See [third-party notices](THIRD_PARTY_NOTICES.md) for source attribution and applicable license texts.
