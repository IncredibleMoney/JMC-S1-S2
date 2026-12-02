# JMC-S1/2: Joint Masked Autoencoding and Contrastive Learning for Multimodal Sentinel-1/2 Imagery

Official implementation of the JMC-S1/2 pixel-reconstruction model (IGARSS 2026 oral presentation).

Chen Qian, Tang Liu, Bingxian Wu, Yuxiang Lu and Ling Yao

[Paper (IEEE DOI)](https://doi.org/10.1109/IGARSS60577.2026.11730307) · [Conference program](https://2026.ieeeigarss.org/view_paper.php?PaperNum=2201&SessionID=1735)

## Method

JMC-S1/2 learns representations from paired Sentinel-1 SAR and Sentinel-2 RGB patches with a single shared ViT encoder. Modality-specific tokenizers feed the encoder disjoint visible patch locations from both sensors. Lightweight decoders reconstruct masked pixels, and an exponential moving average teacher aligns student CLS representations across views using DINO-style self-distillation. The teacher processes unmasked Sentinel-2 RGB views.

![Figure 1. JMC-S1/2 framework showing masked optical and SAR reconstruction and RGB-only teacher distillation.](fig/framework.png)

**Figure 1. JMC-S1/2 pretraining framework.** The student reconstructs masked Sentinel-1 VV/VH and Sentinel-2 RGB patches. The RGB-only EMA teacher provides cross-view supervision through the CLS projections.

## Paper results

The paper pretrained ViT-Small on SEN12MS with Sentinel-2 RGB and Sentinel-1 VV/VH, using 200 epochs, a global batch size of 8,192, AdamW, and a learning rate of `4.8e-3` on 64 DCUs across 16 nodes. Each modality uses a 75% patch mask. The teacher and student temperatures are 0.04 and 0.1, respectively.

The results below are from Tables II and III of the paper. EuroSAT reports test-set Top-1 accuracy. DFC2020 reports semantic segmentation metrics with a UperNet head.

| Pretraining method | EuroSAT linear probe (%) | EuroSAT fine-tune (%) | DFC2020 mIoU (%) | DFC2020 pixel accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| Random initialization | 50.94 | 94.07 | 56.60 | 79.70 |
| MAE (S2 RGB) | 54.65 | 94.31 | 57.07 | 80.11 |
| MultiMAE (S2 RGB + S1 VV/VH) | 62.19 | 94.54 | 57.24 | 80.04 |
| **JMC-S1/2** | **91.52** | **97.15** | **59.94** | **81.72** |

In the EuroSAT ablation (Table IV), adding tokenizer LayerNorm increased linear-probe accuracy from 90.85% to 91.52%. The RGB-only teacher achieved 91.52%, compared with 89.53% for concatenated RGB and SAR tokens and 89.02% for separate RGB and SAR streams.

For downstream evaluation, the paper used AdamW and cross-entropy for 100 epochs on 8 DCUs across two nodes. EuroSAT used a global batch size of 512 and a learning rate of `1e-3`. DFC2020 used a global batch size of 256 and a learning rate of `5e-5`.

## Installation

In a Python 3.10+ environment, install matching versions of PyTorch (2.6+) and torchvision, then run the commands below from the repository root. Pretraining requires Linux with CUDA and NCCL. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -e .
python -m jmc.pretrain --help
```

## Pretraining data

Download [SEN12MS](https://mediatum.ub.tum.de/1474000), the pretraining dataset used in the paper. The loader pairs patches by season, scene, and patch ID. It reads Sentinel-1 VV and VH in that order and Sentinel-2 bands B04, B03, and B02 as RGB. It applies shared spatial augmentation across sensors within each view and produces 224 × 224 training tensors.

**Raw GeoTIFFs.** Install raster and filtering dependencies with `python -m pip install -e '.[sen12ms]'`. Extract both sensors' archives and pass their common root to `--data-dir`. The loader locates matching `.tif` filenames in the seasonal archives and applies the original SAR and optical scaling functions. For JMC, this path derives the filtered SAR reconstruction target with the Lee filter.

```text
SEN12MS/
├── ROIs1158_spring_s1/
│   └── s1_1/ROIs1158_spring_s1_1_p1.tif
└── ROIs1158_spring_s2/
    └── s2_1/ROIs1158_spring_s2_1_p1.tif
```

**Preprocessed NumPy arrays.** The original repository read arrays from `processed_s1/`, `processed_s2/`, and `processed_s1_filtered/` under the data root. The arrays are already scaled and stored as HWC, with two channels for both SAR directories and three for RGB. Keep the SEN12MS patch names and use the same patch IDs across directories. The two MAE baselines only need the first two directories.

Use `--dataset sen1-2` to run the legacy JMC recipe for one-channel SAR PNG inputs.

## Pretraining

This example launches JMC-Small on SEN12MS using one GPU. For multiple GPUs on the same machine, set `--nproc-per-node` to the number of GPUs and adjust the per-GPU batch size. The trainer scales `--base-lr` by the global batch size divided by 256. With the paper's global batch size of 8,192, `--base-lr 1.5e-4` gives a peak learning rate of `4.8e-3`. A JMC `--mask-ratio` of 0.50 keeps half of the spatial positions across the two modalities, divided equally into disjoint sets, giving a 0.75 mask ratio for each modality.

```bash
torchrun --standalone --nproc-per-node=1 -m jmc.pretrain \
  --data-dir /path/to/SEN12MS \
  --output-root outputs \
  --arch jmc-small \
  --batch-size-per-gpu 16 \
  --epochs 200 \
  --mask-ratio 0.50
```

Use `--arch jmc-base` to train JMC-Base. Add `--resume /path/to/last_ckpt.pth` to continue a run. Each run saves its configuration, training log, and checkpoints under `--output-root`. The `model` and `teacher` entries in `last_ckpt.pth` hold the student and EMA teacher weights.

### MAE and MultiMAE baselines

Use the same pretraining command with `--arch mae-small --mask-ratio 0.75` for optical MAE or `--arch multimae-small --mask-ratio 0.50` for the original project's RGB + VV/VH MultiMAE baseline. Both variants optimize pixel reconstruction and save weights under the `model` checkpoint key.

### JMC ablations

Use `--no-tokenizer-layernorm` for the tokenizer normalization ablation. Set `--teacher-input concat` or `--teacher-input separate` for the two RGB + VV/VH teacher variants. The default uses an RGB-only teacher.

## Extracting features

This example loads a JMC-Small checkpoint created by the pretraining command and extracts a joint CLS embedding. Replace the placeholder tensors with co-registered, normalized S2 RGB and S1 SAR inputs at 224 × 224.

```python
import torch

from jmc.models.jmc import jmc_vit_small
from jmc.utils import load_weights

encoder = jmc_vit_small(mode="finetune", in_chans=[3, 2]).eval()
load_weights(encoder, "path/to/last_ckpt.pth", checkpoint_key="model")

optical = torch.zeros(1, 3, 224, 224)
sar = torch.zeros(1, 2, 224, 224)

with torch.inference_mode():
    features = encoder(optical, sar, return_cls_token=True)

print(features.shape)  # torch.Size([1, 384])
```

## Downstream training and evaluation

### EuroSAT classification

Pass separate training and evaluation directories, each containing the same class subdirectories of RGB images. Use `--linear-probe` to freeze the encoder. Omitting the flag fine-tunes the encoder with a linear classification head.

```bash
python -m jmc.downstream eurosat \
  --train-dir /path/to/eurosat/train --eval-dir /path/to/eurosat/test \
  --pretrained-weights /path/to/pretraining/last_ckpt.pth \
  --linear-probe --output-dir outputs/eurosat
```

### DFC2020 semantic segmentation

Install GeoTIFF support with `python -m pip install -e '.[segmentation]'`. Each split directory must contain `s2_filtered/` and `dfc_filtered/` with matching `.tif` filenames. The example uses Sentinel-2 bands 4, 3, and 2 as RGB and fine-tunes a UperNet head. Mask values should be integer class IDs from 0 to 10, with 255 ignored by default. Adjust `--num-classes` and `--ignore-index` to match your prepared labels.

```bash
python -m jmc.downstream dfc2020 \
  --train-dir /path/to/dfc2020/train --eval-dir /path/to/dfc2020/val \
  --pretrained-weights /path/to/pretraining/last_ckpt.pth \
  --output-dir outputs/dfc2020
```

The examples use ViT-Small and default to a two-channel SAR tokenizer for multimodal checkpoints. Use `--backbone mae` or `--backbone multimae` for baselines, `--from-scratch` for random initialization, or `--sar-channels 1` for legacy JMC weights. The downstream heads take optical inputs. Each run writes `metrics.jsonl` and `last_ckpt.pth`. For evaluation only, pass `--eval-checkpoint /path/to/downstream/last_ckpt.pth` and `--eval-dir` using the same model options. The metrics are reported as fractions from 0 to 1. Paper checkpoints and the original downstream split files are currently unavailable in this release.

The release includes both baseline models and the metrics used by the downstream entry point. [MAE](src/models/mae.py) · [MultiMAE](src/models/multimae.py) · [Classification metrics](src/utils/utils.py) · [Segmentation metrics](src/utils/segmentation_metrics.py)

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

The implementation builds on MAE, DINO, timm, and DeiT.
