"""Build the pixel, label / fold and descriptor caches in CACHE_DIR from the PolyU-v2 dataset (file layout: safe/data.py).

    POLYU_DIR=/path/to/PolyUv2_Dataset python -m safe.prepare_data [--workers 12]

Dataset layout: data_list.json (train / val id lists), demosaiced/<id>.png, gt/<id>.json (white_point).
Existing cache files are kept; delete one to rebuild it.  Disk: 4.0 GB.  About 2 minutes with 12 workers.
Training also needs the augmentation caches: training/prepare_aug.py.
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch

from .config import CACHE_DIR, DATASET_DIR, FOLD_SEED, N_FOLDS, SCALES, SIZE
from .data import load_image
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
    """-> gate (n,85,4), spec (n,85,2), routing (n,8).  A float sum depends on how torch chunks it across
    threads: full images use 8 threads (this process), tiles 1 (the pool).  Kept so that the caches, and with
    them training, reproduce the released checkpoints bit for bit."""
    with Pool(workers, _init, (1,)) as pool:
        tiles = pool.map_async(_tiles, jobs, chunksize=16)
        _init(8)
        g0, s0, stats = map(np.stack, zip(*map(_full, jobs)))
        gate, spec = map(np.stack, zip(*tiles.get()))
    return np.concatenate([g0[:, None], gate], 1), np.concatenate([s0[:, None], spec], 1), np.concatenate([g0, stats], 1)


def build_pixels():
    lists = json.loads((DATASET_DIR / 'data_list.json').read_text())
    ids = [str(i) for i in lists['train'] + lists['val']]
    pixels = np.lib.format.open_memmap(CACHE_DIR / 'pixels_512.npy', mode='w+', dtype=np.float32, shape=(len(ids), SIZE, SIZE, 3))
    labels = np.empty((len(ids), 3), np.float32)
    for i, name in enumerate(ids):
        pixels[i] = load_image(DATASET_DIR / 'demosaiced' / f'{name}.png')
        labels[i] = json.loads((DATASET_DIR / 'gt' / f'{name}.json').read_text())['white_point']
    pixels.flush()
    np.random.seed(FOLD_SEED)
    perm, size = np.random.permutation(len(ids)), len(ids) // N_FOLDS
    folds = {f'fold_{f}': perm[f * size:(f + 1) * size if f < N_FOLDS - 1 else len(ids)] for f in range(N_FOLDS)}
    np.savez(CACHE_DIR / 'meta.npz', ids=np.asarray(ids), labels=labels, **folds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not ((CACHE_DIR / 'pixels_512.npy').exists() and (CACHE_DIR / 'meta.npz').exists()):
        print('pixels + meta ...', flush=True)
        build_pixels()
    if not (CACHE_DIR / 'descriptors.npz').exists():
        print('descriptors ...', flush=True)
        n = len(np.load(CACHE_DIR / 'meta.npz')['labels'])
        gate, spec, routing = describe_all([(i, None) for i in range(n)], a.workers)
        np.savez(CACHE_DIR / 'descriptors.npz', gate=gate, spec=spec, routing=routing)
    print('caches ready in', CACHE_DIR)


if __name__ == '__main__':
    main()
