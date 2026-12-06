<p align="center">
  <img src="assets/logo.webp" width="480" alt="SAFE logo">
</p>

<h1 align="center">
  SAFE: Scene-Aware Feature Modulation for Color Constancy with Learned Color Space in Pure-Color Scenes
</h1>

<p align="center">
  <a href="https://ntuneillee.github.io/">Yuan-Kang Lee</a><sup>1</sup> ·
  <a href="https://brianchen1120.github.io">Kuan-Lin Chen</a><sup>2</sup> ·
  <a href="https://scholar.google.com/citations?user=ZJFH87AAAAAJ&hl=en&oi=sra">Chih-Heng Chang</a><sup>2</sup> ·
  <a href="https://www.ee.ntu.edu.tw/profile1.php?teacher_id=942019">Jian-Jiun Ding</a><sup>2</sup>
  <br>
  <sup>1</sup>MediaTek Inc. · <sup>2</sup>National Taiwan University
  <br>
</p>

<h3 align="center">
  🌐 <a href="https://ntuneillee.github.io/research/safe/">Project Page</a> |
  📄 <a href="https://arxiv.org/abs/2608.13967">Paper</a>
</h3>

<p align="center">
  <img src="assets/teaser.webp" width="100%" alt="SAFE color correction comparison on a pure-color scene">
</p>

**TL;DR** SAFE estimates the illuminant from regional white points, even when a single surface color dominates the image.

This repository is the official PyTorch code for PolyU-v2: data preparation, two-stage training, 3-fold
evaluation, single-image inference, and the 18 released checkpoints (3 seeds × 3 folds × 2 stages).

## Table of Contents

- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data](#data)
- [Evaluate the Released Checkpoints](#evaluate-the-released-checkpoints)
- [Train from Scratch](#train-from-scratch)
- [Single Image](#single-image)
- [Reproducibility](#reproducibility)
- [License](#license)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)

## Repository Structure

```
.
├── safe/                    # shared by inference and training
│   ├── config.py            # paths (environment variables), protocol and model constants
│   ├── data.py              # image reading, cached dataset
│   ├── features.py          # static scene descriptors (CPU) and per-candidate illuminant features (GPU)
│   ├── metrics.py           # angular error and the five metrics
│   ├── model.py             # the SAFE network, checkpoint loading
│   └── prepare_data.py      # dataset -> cache/ (pixels, descriptors, folds)
├── inference/               # imports only safe/
│   ├── evaluate.py          # 3-fold evaluation, prints the five metrics
│   └── infer_image.py       # illuminant of one image
├── training/
│   ├── config.py            # training hyperparameters
│   ├── augment.py           # illuminant augmentation
│   ├── prepare_aug.py       # augmentation caches (training only)
│   └── train.py             # Stage 1 / Stage 2 training
├── checkpoints/             # s<seed>/stage<1|2>_fold<0|1|2>.pt, seeds 200, 201, 202
├── assets/                  # README figures
└── requirements.txt
```

All commands run from the repository root.

## Installation

```bash
git clone https://github.com/NTUneillee/SAFE-ColorConstancy.git
cd SAFE-ColorConstancy
pip install -r requirements.txt     # install the PyTorch build for your CUDA first (pytorch.org)
```

Training needs a GPU with about 13 GB free (`SAFE_PIXELS_ON_GPU=0` keeps the 4 GB pixel cache in host memory
instead: same results, slower). Evaluation and single-image inference also run on the CPU.

## Data

Download the PolyU Pure Color Dataset V2 (download link in the [ePCC repository](https://github.com/NonBee98/epcc)) and
point `POLYU_DIR` at it:

```bash
export POLYU_DIR=/path/to/PolyUv2_Dataset     # data_list.json (keys train, val), demosaiced/<id>.png, gt/<id>.json
python -m safe.prepare_data                   # writes cache/ (about 4 GB, a few minutes with 12 workers)
```

## Evaluate the Released Checkpoints

Needs `cache/` from `safe.prepare_data`.

```bash
python -m inference.evaluate --stage 1 --runs checkpoints
python -m inference.evaluate --stage 2 --runs checkpoints
```

## Train from Scratch

Three-fold cross-validation, following the training protocol of [CLCC](https://github.com/chang810249/CLCC-CVPR21) (Lo et al.,
*CLCC: Contrastive Learning for Color Constancy*, CVPR 2021).

```bash
python -m training.prepare_aug                # augmentation caches -> cache/ (about 15 min with 12 workers)
for seed in 200 201 202; do
  python -m training.train --stage 1 --seed $seed    # -> runs/s$seed/stage1_fold{0,1,2}.pt
  python -m training.train --stage 2 --seed $seed    # -> runs/s$seed/stage2_fold{0,1,2}.pt, starts from stage 1
done
python -m inference.evaluate --stage 1
python -m inference.evaluate --stage 2
```

About 3 hours in total on one RTX 5090. `--folds` trains a subset of the folds.

## Single Image

```bash
python -m inference.infer_image --ckpt checkpoints/s200/stage2_fold0.pt image.png   # linear RGB, 8 or 16 bit
```

## Reproducibility

`evaluate.py` with the released checkpoints prints the PolyU-v2 numbers of Table 1 of the paper. Retraining
reproduces the checkpoints bit for bit on the tested setup (RTX 5090, PyTorch 2.10.0+cu128); other hardware or
library versions give seed-level differences.

## License

Apache-2.0 for the code ([`LICENSE`](LICENSE)). The PolyU Pure Color Dataset V2 keeps its own terms.

## Acknowledgement

SAFE is trained and evaluated on the [PolyU Pure Color Dataset V2](https://github.com/NonBee98/epcc) (Liu and Wei, *Color Constancy From a Pure
Color View: An Edge-Aware Algorithm for a Wider Application*, Color Research & Application, 2026).

## Citation

```bibtex
@article{lee2026safe,
  author  = {Lee, Yuan-Kang and Chen, Kuan-Lin and Chang, Chih-Heng and Ding, Jian-Jiun},
  title   = {{SAFE}: Scene-Aware Feature Modulation for Color Constancy with Learned Color Space in Pure-Color Scenes},
  journal = {arXiv preprint arXiv:2608.13967},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.13967}
}
```
