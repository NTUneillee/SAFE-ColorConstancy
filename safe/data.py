"""Image reading, the cached PolyU-v2 arrays and batch assembly.

Cache files (written by safe/prepare_data.py into CACHE_DIR):
  pixels_512.npy    (N,512,512,3) float32 linear RGB in [0,1]
  meta.npz          ids (N,), labels (N,3) ground-truth illuminants, fold_0 / fold_1 / fold_2 image indices
  descriptors.npz   gate (N,85,4), spec (N,85,2) per candidate, routing (N,8)
"""
import cv2
import numpy as np
import torch

from .config import CACHE_DIR, N_FOLDS, PIXELS_ON_GPU, SIZE


def load_image(path):
    """8/16-bit linear RGB image file -> (SIZE,SIZE,3) float32 in [0,1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f'could not read image: {path}')
    img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    img = np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 0.0, 1.0)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def float_tensors(device, **arrays):
    return {k: torch.as_tensor(v).float().to(device) for k, v in arrays.items()}


class PolyU:
    """The cached dataset on `device`; `batch` assembles model inputs for a list of image indices."""

    def __init__(self, device):
        self.device = device
        meta = np.load(CACHE_DIR / 'meta.npz')
        self.ids, self.labels_np = meta['ids'], meta['labels']
        self.folds = [meta[f'fold_{i}'] for i in range(N_FOLDS)]
        pix = CACHE_DIR / 'pixels_512.npy'
        self.pixels = torch.from_numpy(np.load(pix)).to(device) if PIXELS_ON_GPU else np.load(pix, mmap_mode='r')
        d = np.load(CACHE_DIR / 'descriptors.npz')
        labels = torch.from_numpy(self.labels_np)
        target = torch.stack([v / (v.sum() + 1e-9) for v in labels])      # row by row: a vectorised division rounds differently
        self.arrays = float_tensors(device, routing=d['routing'], gate=d['gate'], spec=d['spec'], illum=labels, target=target)

    def batch(self, idx):
        """idx (B,) image indices -> dict(px (B,3,H,W), routing, gate, spec, illum, target)."""
        px = self.pixels[idx.to(self.device)] if PIXELS_ON_GPU else torch.from_numpy(self.pixels[idx.numpy()]).to(self.device)
        idx = idx.to(self.device)
        return dict({name: v[idx] for name, v in self.arrays.items()}, px=px.permute(0, 3, 1, 2).contiguous())
