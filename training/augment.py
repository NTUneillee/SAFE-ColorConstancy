"""Illuminant-rescale augmentation: every training image relit to the illuminant of other training images.

Cache files (written by training/prepare_aug.py into CACHE_DIR), one per held-out fold f:
  aug_fold{f}.npz   K_AUG variants of fold f's training images: train_idx (n,), scale (K,n,3), illum (K,n,3),
                    scene_desc (K,n,8), modulation (K,n,85,4), specular (K,n,85,2) (safe/features.py)
  aug_fold{f}.fingerprint   the dataset it was built from (safe/data.py)
"""
import random
from types import SimpleNamespace

import numpy as np
import torch

from safe.config import CACHE_DIR
from safe.data import check_stamp, float_tensors

from .config import K_AUG


def train_indices(folds, fold):
    return np.concatenate([f for i, f in enumerate(folds) if i != fold])


class AugDraws(torch.utils.data.Dataset):
    """Training sampler item: (image index, augmentation variant k, or -1 for the original image).
    Caveat: every DataLoader worker starts from its own copy of the same random.Random(seed), so all workers draw
    the same sequence; in Stage 2 (workers restart every epoch, the main-process copy never advances) the sequence
    also restarts every epoch.  Kept so that retraining reproduces the released checkpoints bit for bit."""

    def __init__(self, indices, aug_prob, seed):
        self.indices, self.aug_prob, self.rng = indices, aug_prob, random.Random(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        k = self.rng.randrange(K_AUG) if self.rng.random() < self.aug_prob else -1
        return int(self.indices[i]), k


def load_aug(data, fold):
    """The augmentation cache of `fold` on data.device."""
    if not (CACHE_DIR / f'aug_fold{fold}.npz').exists():
        raise SystemExit(f'aug_fold{fold}.npz not found in {CACHE_DIR}: run `python -m training.prepare_aug`')
    check_stamp(f'aug_fold{fold}', data.fingerprint)
    cache = np.load(CACHE_DIR / f'aug_fold{fold}.npz')
    assert (cache['train_idx'] == train_indices(data.folds, fold)).all(), 'augmentation cache does not match the folds'
    illum = torch.from_numpy(cache['illum'].astype(np.float32))
    # norm-normalised here, sum-normalised in train.py: the angular loss ignores scale; both kept for bit-exactness
    target = torch.stack([v / (v.norm() + 1e-9) for v in illum.view(-1, 3)]).view_as(illum)
    pos = torch.full((len(data.labels_np),), -1, dtype=torch.long)
    pos[torch.from_numpy(cache['train_idx'])] = torch.arange(len(cache['train_idx']))
    return SimpleNamespace(pos=pos.to(data.device), scale=torch.from_numpy(cache['scale']).to(data.device),
                           arrays=float_tensors(data.device, scene_desc=cache['scene_desc'],
                                                modulation=cache['modulation'], specular=cache['specular'],
                                                illum=illum, target=target))


def apply_aug(batch, idx, k, aug):
    """Replace, in place, the images of `batch` (= data.batch(idx)) whose k >= 0 by variant k of `aug`."""
    device = batch['px'].device
    rows = (k >= 0).nonzero().flatten().to(device)
    if len(rows):
        ka, pos = k.to(device)[rows], aug.pos[idx.to(device)[rows]]
        batch['px'][rows] = (batch['px'][rows] * aug.scale[ka, pos].view(-1, 3, 1, 1)).clamp_(0.0, 1.0)
        for name, v in aug.arrays.items():
            batch[name][rows] = v[ka, pos]
    return batch
