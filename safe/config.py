"""Paths, protocol constants and model constants of SAFE on PolyU-v2 (training hyperparameters: training/config.py)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get('POLYU_DIR', ROOT / 'data' / 'PolyUv2_Dataset'))
CACHE_DIR = Path(os.environ.get('SAFE_CACHE', ROOT / 'cache'))
RUNS_DIR = Path(os.environ.get('SAFE_RUNS', ROOT / 'runs'))
# 1: the pixel cache lives on the GPU (4 GB of GPU memory); 0: it stays memory-mapped on disk
PIXELS_ON_GPU = os.environ.get('SAFE_PIXELS_ON_GPU', '1') == '1'

SIZE = 512                 # images are resized to SIZE x SIZE
SCALES = (2, 4, 8)         # tile grids; candidates = full image + 4 + 16 + 64 tiles
SEEDS = (200, 201, 202)
N_FOLDS, FOLD_SEED = 3, 42

HIDDEN, LAYERS = 80, 7
LCS_TAU = {1: 1.2118245213165653, 2: 2.2392806042610687}      # softmax temperature of the colour axis, per stage
SRM_RADII = (0.10, 0.20, 0.40)
SRM_STRIDE = 4             # evidence pixels = every 4th pixel of the 4x-pooled image
