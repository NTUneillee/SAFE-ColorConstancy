"""Build the augmentation caches aug_fold{0,1,2}.npz in CACHE_DIR (file layout: training/augment.py).

    python -m training.prepare_aug [--workers 12]     # after safe/prepare_data.py; about 15 minutes with 12 workers

Every training image is relit to the illuminant of a random training image of the same fold, K_AUG times.
Existing cache files are kept; delete one to rebuild it.  A cache built from another dataset or by an earlier
version of this code, or without a fingerprint, is refused, not replaced.
Disk: about 45 MB.
"""
import argparse

import numpy as np

from safe.config import CACHE_DIR, N_FOLDS
from safe.data import check_stamp, fingerprint, save_npz
from safe.prepare_data import describe_all

from .augment import train_indices
from .config import AUG_CACHE_SEED, K_AUG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12, help='worker processes')
    args = ap.parse_args()
    if not all((CACHE_DIR / f).exists() for f in ('meta.npz', 'pixels_512.npy')):
        raise SystemExit(f'cache not found in {CACHE_DIR}: run `python -m safe.prepare_data` first')
    meta = np.load(CACHE_DIR / 'meta.npz')
    fp = fingerprint(meta)
    check_stamp('shared', fp)
    labels, folds = meta['labels'], [meta[f'fold_{f}'] for f in range(N_FOLDS)]
    rng = np.random.default_rng(AUG_CACHE_SEED)      # one generator runs through the folds in order
    for fold in range(N_FOLDS):
        train_idx = train_indices(folds, fold)
        n = len(train_idx)
        illum = np.stack([labels[train_idx][rng.choice(n, size=n, replace=True)] for _ in range(K_AUG)])   # (K,n,3)
        out = CACHE_DIR / f'aug_fold{fold}.npz'
        if out.exists():
            check_stamp(f'aug_fold{fold}', fp)
            continue
        print(f'augmentation fold {fold} ...', flush=True)
        scale = illum / (labels[train_idx] + 1e-9)
        jobs = [(int(train_idx[i]), scale[k, i]) for k in range(K_AUG) for i in range(n)]
        modulation, specular, scene_desc = describe_all(jobs, args.workers)
        save_npz(out, train_idx=train_idx.astype(np.int64), scale=scale, illum=illum,
                 scene_desc=scene_desc.reshape(K_AUG, n, -1),
                 modulation=modulation.reshape(K_AUG, n, *modulation.shape[1:]),
                 specular=specular.reshape(K_AUG, n, *specular.shape[1:]))
        (CACHE_DIR / f'aug_fold{fold}.fingerprint').write_text(fp)
    print('augmentation caches ready in', CACHE_DIR)


if __name__ == '__main__':
    main()
