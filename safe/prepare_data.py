"""Build the pixel, label / fold and descriptor caches in CACHE_DIR from the PolyU-v2 dataset.

    POLYU_DIR=/path/to/PolyUv2_Dataset python -m safe.prepare_data [--workers 12]

Dataset layout: data_list.json (train / val id lists), demosaiced/<id>.png, gt/<id>.json (white_point).
Cache layout: safe/data.py.
Existing cache files are kept; delete one to rebuild it (pixels_512.npy and meta.npz are rebuilt together when
either is missing).  pixels_512.npy appears only once every image is in it, then shared.fingerprint and meta.npz: a
rerun continues after the last complete step.  A missing or unreadable image stops the build.  If the caches were
built from another dataset (other image ids, labels or folds) or by an earlier version of this code, or nothing
tells what they were built from, the script exits and names the files to delete; it deletes none itself.
Disk: 4.0 GB.  A few minutes with 12 workers.
Training also needs the augmentation caches: training/prepare_aug.py.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from .config import CACHE_DIR, DATASET_DIR, FOLD_SEED, N_FOLDS, SCALES, SIZE
from .data import check_stamp, fingerprint, load_image, save_npz
from .features import scene_descriptors, tile_descriptors, to_chw

_pixels = None


def _init(threads):
    global _pixels
    torch.set_num_threads(threads)
    _pixels = np.load(CACHE_DIR / 'pixels_512.npy', mmap_mode='r')


def _image(job):
    """(image index, RGB scale or None) -> the (relit) image, (3,H,W)."""
    index, scale = job
    px = np.array(_pixels[index], dtype=np.float32)
    if scale is not None:
        px = np.clip(px * scale[None, None, :], 0.0, 1.0)
    return to_chw(px)


def _full(job):
    return scene_descriptors(_image(job))


def _tiles(job):
    return tile_descriptors(_image(job), SCALES)


def describe_all(jobs, workers):
    """-> modulation (n,85,4), specular (n,85,2), scene_desc (n,8).  A float sum depends on how torch
    chunks it across threads: full images use 8 threads (this process), tiles 1 (the pool).  Kept so that the
    caches, and with them training, reproduce the released checkpoints bit for bit."""
    with Pool(workers, _init, (1,)) as pool:
        tiles = pool.map_async(_tiles, jobs, chunksize=16)
        _init(8)
        full_modulation, full_specular, color_aware_desc = map(np.stack, zip(*map(_full, jobs)))
        modulation, specular = map(np.stack, zip(*tiles.get()))
    return (np.concatenate([full_modulation[:, None], modulation], 1),
            np.concatenate([full_specular[:, None], specular], 1),
            np.concatenate([full_modulation, color_aware_desc], 1))


def read_meta():
    """The dataset in DATASET_DIR -> the fields of meta.npz: ids, labels, fold_0 / fold_1 / fold_2."""
    if not (DATASET_DIR / 'data_list.json').exists():
        raise SystemExit(f'PolyU-v2 dataset not found in {DATASET_DIR}: set POLYU_DIR')
    lists = json.loads((DATASET_DIR / 'data_list.json').read_text())
    ids = [str(i) for i in lists['train'] + lists['val']]
    labels = np.empty((len(ids), 3), np.float32)
    for i, name in enumerate(ids):
        labels[i] = json.loads((DATASET_DIR / 'gt' / f'{name}.json').read_text())['white_point']
    np.random.seed(FOLD_SEED)
    perm, size = np.random.permutation(len(ids)), len(ids) // N_FOLDS
    folds = {f'fold_{f}': perm[f * size:(f + 1) * size if f < N_FOLDS - 1 else len(ids)] for f in range(N_FOLDS)}
    return dict(ids=np.asarray(ids), labels=labels, **folds)


def build_pixels(meta, fp):
    """pixels_512.npy, shared.fingerprint (= fp), meta.npz.  The pixels are written to a temporary file that becomes
    pixels_512.npy only once every image is in it: the two files exist together only after a complete build."""
    path, tmp = CACHE_DIR / 'pixels_512.npy', CACHE_DIR / 'tmp_pixels_512.npy'
    path.unlink(missing_ok=True)      # a symlink is replaced, not written through; never two pixel arrays on disk
    pixels = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(meta['ids']), SIZE, SIZE, 3))
    for i, name in enumerate(meta['ids']):
        try:
            pixels[i] = load_image(DATASET_DIR / 'demosaiced' / f'{name}.png')
        except (OSError, ValueError) as e:      # missing, unreadable or unsupported image: its path, no traceback
            raise SystemExit(e)
    pixels.flush()
    del pixels
    os.replace(tmp, path)
    (CACHE_DIR / 'shared.fingerprint').write_text(fp)      # before meta.npz, which therefore never lacks it
    save_npz(CACHE_DIR / 'meta.npz', **meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12, help='worker processes')
    args = ap.parse_args()
    meta = read_meta()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(meta)
    if (CACHE_DIR / 'meta.npz').exists() or (CACHE_DIR / 'shared.fingerprint').exists():
        check_stamp('shared', fp)      # this code writes the stamp before meta.npz (build_pixels)
    else:   # only a stamp of their own (augmentation caches have one, descriptors.npz never) vouches for the rest
        rest = [f for f in (CACHE_DIR / 'descriptors.npz', *sorted(CACHE_DIR.glob('aug_fold*.npz'))) if f.exists()]
        unknown = [f.name for f in rest if not f.with_suffix('.fingerprint').exists()]
        if unknown:
            raise SystemExit(f'descriptor/augmentation caches of unknown origin in {CACHE_DIR} (no meta.npz, no '
                             f'fingerprint): delete {" ".join(unknown)} there or set SAFE_CACHE to an empty directory, '
                             'then rerun')
        for f in rest:
            check_stamp(f.stem, fp)
    (CACHE_DIR / 'tmp_pixels_512.npy').unlink(missing_ok=True)      # left by an interrupted run
    if not ((CACHE_DIR / 'pixels_512.npy').exists() and (CACHE_DIR / 'meta.npz').exists()):
        print('pixels + meta ...', flush=True)
        build_pixels(meta, fp)
    if not (CACHE_DIR / 'descriptors.npz').exists():
        print('descriptors ...', flush=True)
        n = len(np.load(CACHE_DIR / 'meta.npz')['labels'])
        modulation, specular, scene_desc = describe_all([(i, None) for i in range(n)], args.workers)
        save_npz(CACHE_DIR / 'descriptors.npz', modulation=modulation, specular=specular, scene_desc=scene_desc)
    (CACHE_DIR / 'shared.fingerprint').write_text(fp)
    print('caches ready in', CACHE_DIR)


if __name__ == '__main__':
    main()
