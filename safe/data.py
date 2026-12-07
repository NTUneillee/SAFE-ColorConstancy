"""Image reading, the cached PolyU-v2 arrays and batch assembly.

Cache files (written by safe/prepare_data.py into CACHE_DIR):
  pixels_512.npy    (N,512,512,3) float32 linear RGB in [0,1]
  meta.npz          ids (N,), labels (N,3) ground-truth illuminants, fold_0 / fold_1 / fold_2 image indices
  descriptors.npz   modulation (N,85,4), specular (N,85,2) per candidate, scene_desc (N,8) (safe/features.py)
  *.fingerprint     which dataset, and which cache version, a cache was built from (see `fingerprint`)
"""
import hashlib
import os

import cv2
import numpy as np
import torch

from .config import CACHE_DIR, N_FOLDS, PIXELS_ON_GPU, SIZE


def load_image(path):
    """8/16-bit linear RGB image file -> (SIZE,SIZE,3) float32 in [0,1]."""
    if not os.path.isfile(path):      # checked first: OpenCV would also print a warning
        raise FileNotFoundError(f'image not found: {path}')
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f'could not read image: {path}')
    if img.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'{path}: {img.dtype} image; only 8-bit and 16-bit images are supported')
    img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    img = np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 0.0, 1.0)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


CACHE_VERSION = 2          # part of the fingerprint: bump when the same dataset would give other cache files


def fingerprint(meta):
    """Identity of the dataset behind a cache: CACHE_VERSION + ordered image ids, labels and folds (meta.npz fields).
    Image bytes are not hashed: an image replaced under an unchanged id goes unnoticed; delete the cache by hand
    in that case."""
    h = hashlib.sha256(str(CACHE_VERSION).encode())
    for k in ('ids', 'labels', *(f'fold_{f}' for f in range(N_FOLDS))):
        arr = np.ascontiguousarray(meta[k])
        h.update(f'{k} {arr.dtype} {arr.shape}'.encode() + arr.tobytes())
    return h.hexdigest()


def check_stamp(name, fp):
    """Exit unless cache `name` was built from the dataset with fingerprint `fp`, as its stamp file says.  A cache
    without a stamp is refused.  Nothing is ever deleted here."""
    stamp = CACHE_DIR / f'{name}.fingerprint'
    found = stamp.read_text() if stamp.exists() else None
    if found != fp:
        files = 'pixels_512.npy meta.npz descriptors.npz shared.fingerprint' if name == 'shared' else \
            f'{name}.npz {name}.fingerprint'
        problem = 'has no fingerprint, so its origin is unknown' if found is None else \
            'was built from a different dataset or by an earlier version of this code (fingerprint mismatch)'
        raise SystemExit(f'the {name} cache in {CACHE_DIR} {problem}: '
                         f'delete {files} there or set SAFE_CACHE to an empty directory, then rerun')


def save_npz(path, **arrays):
    """np.savez via a temporary file in the same directory: an interrupted run leaves no truncated cache behind."""
    tmp = path.with_name('tmp_' + path.name)
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def float_tensors(device, **arrays):
    return {k: torch.as_tensor(v).float().to(device) for k, v in arrays.items()}


class PolyU:
    """The cached dataset on `device`; `batch` assembles model inputs for a list of image indices."""

    def __init__(self, device):
        self.device = device
        if not all((CACHE_DIR / f).exists() for f in ('meta.npz', 'pixels_512.npy', 'descriptors.npz')):
            raise SystemExit(f'cache not found in {CACHE_DIR}: run `python -m safe.prepare_data`')
        meta = np.load(CACHE_DIR / 'meta.npz')
        self.fingerprint = fingerprint(meta)
        check_stamp('shared', self.fingerprint)
        self.ids = meta['ids']
        self.labels_np = meta['labels']
        self.folds = [meta[f'fold_{i}'] for i in range(N_FOLDS)]
        pix = CACHE_DIR / 'pixels_512.npy'
        self.pixels = torch.from_numpy(np.load(pix)).to(device) if PIXELS_ON_GPU else np.load(pix, mmap_mode='r')
        d = np.load(CACHE_DIR / 'descriptors.npz')
        self.arrays = float_tensors(device, scene_desc=d['scene_desc'], modulation=d['modulation'],
                                    specular=d['specular'])

    def heldout_ids(self, fold):
        """Image ids (str list) of fold `fold`: the images its model is scored on, as checkpoints record them."""
        return self.ids[self.folds[fold]].tolist()

    def batch(self, idx):
        """idx (B,) image indices -> dict(px (B,3,H,W), scene_desc, modulation, specular); training adds
        illum, target."""
        px = (self.pixels[idx.to(self.device)] if PIXELS_ON_GPU else
              torch.from_numpy(self.pixels[idx.numpy()]).to(self.device))
        idx = idx.to(self.device)
        return dict({name: v[idx] for name, v in self.arrays.items()}, px=px.permute(0, 3, 1, 2).contiguous())
