<div align="center">

# CoordFormer
### Give Me Any Coordinates and I Will Give You Labels

[![WACV 2027](https://img.shields.io/badge/WACV-2027-1F3BD0)](https://wacv.thecvf.com/Conferences/2027) [![arXiv](https://img.shields.io/badge/arXiv-2609.08660-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.08660) [![Project page](https://img.shields.io/badge/Project-page-11181B?logo=githubpages&logoColor=white)](https://iacopo97.github.io/CoordFormer/) [![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Iacopo Curti**<sup>1</sup> · **Pierluigi Zama Ramirez**<sup>2</sup> · **Alioscia Petrelli**<sup>3</sup> · **Luigi Di Stefano**<sup>1</sup>

<sup>1</sup>CVLab, University of Bologna &nbsp;·&nbsp; <sup>2</sup>Ca' Foscari University of Venice &nbsp;·&nbsp; <sup>3</sup>SINA

<img src="https://iacopo97.github.io/CoordFormer/assets/teaser.jpg" alt="CoordFormer segmentation results on MaSS13K, DIS5K and KPIs" width="100%">

<p><em>Segmentation results on MaSS13K (left), DIS5K (center) and KPIs (right). CoordFormer predicts labels directly at the queried pixel locations, so thin structures and fine boundaries are kept at full resolution.</em></p>

</div>

## What's in this repository

- 🏋️ **Training code**: one script for MaSS13K, DIS5K and KPIs, with the paper's recipe, DDP and an optional
  `torch.compile` mode.
- 📊 **Evaluation code**: the Table 1 protocols for MaSS13K (mIoU, BIoU, BF1, MACs), DIS5K (Fβ, Fβw, M, Sm, Eϕ, HCE)
  and KPIs (whole-slide Dice).
- ⚡ **Efficiency evaluation**: inference time and peak GPU memory vs. image resolution and query batch size (Fig. 5).
- 📦 **Checkpoints**: CoordFormer-S models for the three datasets, on the [Hugging Face Hub](https://huggingface.co/iacopo97/CoordFormer).

**Contents:** [Method](#method) · [Results](#results-paper-table-1) · [Installation](#installation) ·
[Data](#data) · [Checkpoints](#checkpoints) · [Usage](#usage) · [Acknowledgements](#acknowledgements) · [License](#license) ·
[Citation](#citation)

## Method

CoordFormer predicts a class label for any pixel coordinate of a very-high-resolution image.

- **Encoder.** A DINOv3 ViT-S+/16 runs once on the whole image resized to 2048×2048. Tokens from blocks 3, 6, 9 and 12
  are each projected to 96 channels.
- **Query.** Each coordinate is encoded with Fourier features (10 frequencies). Its 8×8 full-resolution patch is
  embedded with a stride-8 convolution. An MLP fuses the two.
- **Localized Cross-Attention (LCA).** The query attends only to the k = 4 encoder tokens of the 2×2 neighbourhood
  around its coordinate, sampled bilinearly from the four levels. This is one cross-attention layer with 12 heads, so
  the cost grows linearly with the number of queries.
- **Head.** BatchNorm and a linear layer produce the logits.
- **Training.** 16384 random coordinates per image, loss 2·CE + 5·Dice + 5·BCE.
- **SEFI (Semantic-Edge-Focused Inference).** The model first queries a stride-8 grid. It then queries again only
  the pixels that lie both near a semantic boundary of that coarse map and on an image edge (Sobel). On MaSS13K this
  queries about 14% of the pixels.

## Results (paper, Table 1)

| Dataset | Split | Metrics | CoordFormer-S (29.9 M params) |
|---|---|---|---|
| MaSS13K | test (1,500) | mIoU / BIoU / BF1 | 92.30 / 52.40 / .5916 |
| MaSS13K | val (500) | mIoU / BIoU / BF1 | 92.53 / 53.24 / .5965 |
| DIS5K | DIS-TE (1–4) | Fβx / Fβw / M / Sm / Eϕm / HCEγ | .899 / .876 / .032 / .900 / .940 / 806 |
| DIS5K | DIS-VD | Fβx / Fβw / M / Sm / Eϕm / HCEγ | .898 / .879 / .032 / .902 / .942 / 787 |
| KPIs | test (12 WSIs) | Dice | 0.9178 |

On the MaSS13K validation set, CoordFormer with SEFI uses 6430 GMACs on average (images of 11-13 Mpx).

## Installation

Tested with Python 3.12, CUDA 12.4 and the versions pinned in `requirements.txt` (torch 2.6.0).
The OpenSlide library for the KPIs slides is installed with them (`openslide-bin`).

```bash
conda create -n CF python=3.12 -y
conda activate CF
pip install -r requirements.txt
```

The launchers in `scripts/` use the `python` of the active environment (`CF`); set `PYTHON=...` to use another one.

## Data

Put the datasets (or links to them) under `data/`. A relative `DATASET.ROOT` in a config is resolved from the
repository root.

```
data/MASS13K/{train,val,test}/*.jpg                    data/MASS13K/annotations/{train,val,test}/*.png
data/DIS5K/{DIS-TR,DIS-VD,DIS-TE1,...,DIS-TE4}/{im/*.jpg,gt/*.png}
data/KPIS/{train,val,test}/Task2_WSI_level/<subset>/<id>_wsi.tiff, <id>_mask.tiff
```

| Dataset | Download | Train / val / test |
|---|---|---|
| MaSS13K | [xiechenxi99/MaSS13K](https://github.com/xiechenxi99/MaSS13K) | 11348 / 500 / 1500 images |
| DIS5K | [project page](https://xuebinqin.github.io/dis/index.html) | 3000 / 470 / 4×500 images |
| KPIs 2024, Task 2 | [challenge page](https://sites.google.com/view/kpis2024/) | 30 / 8 / 12 whole-slide images |

## Checkpoints

The three CoordFormer-S models are on the Hugging Face Hub:
[**iacopo97/CoordFormer**](https://huggingface.co/iacopo97/CoordFormer).

```bash
huggingface-cli download iacopo97/CoordFormer --local-dir checkpoints
```

| file | dataset | selected on |
|---|---|---|
| `checkpoints/mass13k/coordformer_s_mass13k.safetensors` | MaSS13K | val BIoU 53.24 (SEFI) |
| `checkpoints/dis5k/coordformer_s_dis5k.safetensors` | DIS5K | DIS-VD BIoU 55.04 (SEFI) |
| `checkpoints/kpis/coordformer_s_kpis.safetensors` | KPIs | val-crop Dice 0.8963 |

The eval tools find them there by default (a local `checkpoints/coordformer_s_<dataset>.pth` is used first if present),
and `--checkpoint` accepts either format. The weights are fine-tuned from DINOv3 and are distributed under the
[DINOv3 License](https://huggingface.co/iacopo97/CoordFormer/blob/main/LICENSE.md).

Training starts from the DINOv3 ViT-S+/16 weights released by Meta
(`dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth`), placed in `checkpoints/pretrained/`.

## Usage

### Reproduce Table 1 and Fig. 5

| paper | command | output |
|---|---|---|
| Table 1a, MaSS13K test (SEFI) | `scripts/eval.sh 4` | `results/mass13k_test_sefi.json` |
| Table 1a, MACs (val set) | `scripts/eval_macs.sh` | `results/mass13k_val_sefi_macs.json` |
| Table 1b, DIS-TE (1–4) | `scripts/eval.sh 4` | `results/dis5k_test_dense.json` |
| Table 1c, KPIs test | `scripts/eval.sh 4` | `results/kpis_test.json` |
| Fig. 5, time and memory | `CUDA_VISIBLE_DEVICES=<idle gpu> scripts/benchmark.sh` | `results/benchmark/*.{json,md}` |

`scripts/eval.sh` also writes MaSS13K test with dense queries (`results/mass13k_test_dense.json`). The paper does not
report that variant.

Single evaluations:

```bash
torchrun --nproc_per_node 4 tools/eval_mass13k.py --split val            # 92.53 / 53.24 / .5965
torchrun --nproc_per_node 4 tools/eval_mass13k.py --split test --mode dense
torchrun --nproc_per_node 4 tools/eval_dis5k.py --split TE1              # one DIS test subset
torchrun --nproc_per_node 4 tools/eval_kpis.py --slides 18-578 18-579    # selected KPIs slides
```

Every eval tool takes:

- `--checkpoint`
- `--limit N`: first N images only
- `--compile`
- `--out file.json`

The MaSS13K and DIS5K tools also take `--pred-dir` to save colour predictions. Under torchrun each image is scored
once. KPIs slides are read tile by tile (6144×6144) with OpenSlide, so a whole slide is never held in memory.

### Train

```bash
scripts/train.sh configs/mass13k_coordformer_s.yaml 4                    # also dis5k_ / kpis_coordformer_s.yaml
CUDA_VISIBLE_DEVICES=0,1 scripts/train.sh configs/dis5k_coordformer_s.yaml 2 --resume auto
```

The recipe is the same for the three datasets:

- AdamW, lr 1e-4, weight decay 1e-4, no weight decay on 1-D parameters.
- 10 warm-up epochs from 0.1×lr, then poly decay (power 0.9), stepped every iteration.
- bf16 autocast with GradScaler.
- Batch 4 per GPU on 4 GPUs.
- 16384 random queries per image.
- ColorJitter (p = 0.2) and horizontal flip.

Every 5 epochs the model is validated and the best checkpoint is kept:

| dataset | selection metric |
|---|---|
| MaSS13K | val BIoU, SEFI |
| DIS5K | DIS-VD BIoU, SEFI |
| KPIs | mean Dice over 10 fixed 6144² crops per val slide, dense |

The output folder holds `<prefix>_best.pth` (weights of the best validation so far) and
`<prefix>_best_checkpoint.pth` (adds the optimizer, scheduler and scaler states, the epoch and the score). It also holds `<prefix>_last_checkpoint.pth`, written every epoch, a log and
TensorBoard events.

- **Resume:** `--resume auto` or `--resume <file>_checkpoint.pth`.
- **Quick checks:** `--epochs N`, `--max-iters N`, `--val-limit N`.
- **Length:** `TRAIN.EPOCHS` is the maximum number of epochs: 250 for MaSS13K, 450 for DIS5K and 100 for KPIs. The
  best checkpoints of the paper runs came at epochs 150 (MaSS13K), 360 (DIS5K) and 35 (KPIs).
- **LR schedule:** the poly decay is planned over `SCHEDULER.MAX_EPOCHS: 1000` epochs and cut short at `TRAIN.EPOCHS`,
  as in the paper runs, so the LR at epoch 250 is still about 0.77×1e-4. Setting `MAX_EPOCHS` equal to `EPOCHS`
  decays the LR to zero instead, which is a different schedule from the one that trained the released models.
- **Early stopping:** training stops after `TRAIN.EARLY_STOP_PATIENCE: 10` validations (50 epochs) without improvement,
  as the paper uses early stopping. With the best epochs of the paper runs, that is epoch 200 for MaSS13K, 410 for DIS5K
  and 85 for KPIs, always before the maximum. Replayed on the validation curves of those runs, 10 keeps every best
  checkpoint; smaller values stop DIS5K (below 9) or MaSS13K (below 5) before their best epoch. Set it to 0 to turn
  early stopping off.

### torch.compile

`configs/*_compile.yaml` match the base configs except for `MODEL.COMPILE: true`. `--compile` on the eval and
benchmark tools does the same.

- **Training:** the forward is compiled with static shapes. Compilation takes 1–2 min at the first step; the
  validation forward is compiled separately, at the first validation. After that, a training step is about 10–20% faster
  than in eager mode, depending on the GPU. It works with DDP.
- **Inference:** each model call gets a fixed chunk of 50000 queries, with the last chunk padded, so each forward mode
  compiles once.
- **Numerics:** compiled kernels round differently, so results are close to eager mode but not bit-identical. On 3
  MaSS13K val images: mIoU 66.24 vs 66.20. Use eager mode to reproduce the paper numbers.
- **Full compiled evaluation:** `scripts/eval_compile.sh 4` runs the Table 1 evaluations with `--compile` and writes
  `results/*_compile.json`, next to the eager results of `scripts/eval.sh`.
- **Under DDP**, dynamo's graph splitting (`optimize_ddp`) is turned off: with it, the DINOv3 attention builds its full
  fp32 attention matrix and runs out of memory.

### Time and memory benchmark (Fig. 5)

`tools/benchmark_mass13k.py` measures the MaSS13K model on one GPU with synthetic images:

- Resolutions 8000×8000, 3000×4000 and 2000×4000.
- 50000, 9000 and 1000 queries per model call.
- 20 warm-up predictions at 1000², then 10 timed predictions per setting. Before each one the CUDA cache is emptied
  and the peak-memory counters are reset.
- Timed with CUDA events. Reports the mean time and the largest peak of allocated and reserved memory.

`dense` queries every pixel. `sefi` runs the SEFI mask computation and then queries 14% of the pixels, the coordinate
usage measured on MaSS13K. Run it on an idle GPU; timings on a shared GPU are not meaningful.

## Repository layout

```
coordformer/
  models/       coordformer.py (encoder, query encoder, model), lca.py (LCA decoder), head.py, dinov3.py
  datasets/     mass13k.py, dis5k.py, kpis.py (OpenSlide crops)
  transforms.py augmentation and random query sampling
  losses.py     2·CE + 5·Dice + 5·BCE
  optim.py      AdamW, warm-up and poly LR
  inference.py  SEFI, dense and KPIs-tile prediction, MAC counting
  metrics/      MaSS13K (mIoU, BIoU, BF1) and DIS5K (Fβ, Fβw, MAE, Sm, Eϕ, HCE, BIoU)
  engine.py     evaluation loops shared by training and the eval tools
tools/          train.py, eval_mass13k.py, eval_dis5k.py, eval_kpis.py, benchmark_mass13k.py
configs/        {mass13k,dis5k,kpis}_coordformer_s.yaml and *_compile.yaml variants
scripts/        train.sh, eval.sh, eval_macs.sh, eval_compile.sh, benchmark.sh, env.sh
LICENSE.md      non-commercial research licence (University of Bologna, SINA)
THIRD_PARTY_LICENSES.md   licences of the reused code
```

## Acknowledgements

This code builds on:

- [DINOv3](https://github.com/facebookresearch/dinov3): the image encoder.
- [semantic-segmentation](https://github.com/sithu31296/semantic-segmentation) and
  [DELIVER](https://github.com/InSAI-Lab/DELIVER): optimizer, scheduler, data transforms and training helpers.
- [PySODMetrics](https://github.com/lartpang/PySODMetrics) and [DIS](https://github.com/xuebinqin/DIS): the DIS5K
  metrics.

We thank the authors, and the authors of MaSS13K, DIS5K and KPIs for their datasets.

## License

The code is released for non-commercial research and teaching use only; see [LICENSE.md](LICENSE.md).
`coordformer/models/dinov3.py` is vendored from [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
and remains under the [DINOv3 License](https://huggingface.co/iacopo97/CoordFormer/blob/main/LICENSE.md), as do the
released checkpoints. The licences of the other reused code are in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Software developed by Alma Mater Studiorum - University of Bologna (Italy) and SINA S.p.A. (Italy). Alma Mater
Studiorum - University of Bologna (Italy) and SINA S.p.A. (Italy), makes no warranties of any kind on the software and
shall in no event be liable for damages of any kind in connection with the use and exploitation of the software.

## Citation

```bibtex
@inproceedings{curti2027coordformer,
  title     = {{CoordFormer}: Give Me Any Coordinates and I Will Give You Labels},
  author    = {Curti, Iacopo and Zama Ramirez, Pierluigi and Petrelli, Alioscia and Di Stefano, Luigi},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
