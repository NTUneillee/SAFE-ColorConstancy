"""3-fold evaluation: every image is predicted by the model of the fold that held it out.

    python -m inference.evaluate --stage 2 --runs checkpoints     # five metrics per seed and their mean

--runs is a directory of s<seed>/ run directories (default runs/) or one run directory (training/train.py --out).
Only sub-directories named exactly s<seed> are scored, one per seed (others, such as s200_backup, are skipped).
Every checkpoint must hold the stage, fold and seed its path names, and record as its held-out images (heldout_ids)
exactly the images of its fold in the cache.
The held-out fold also selected each model's epoch during training (training/train.py).
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch

from safe.config import N_FOLDS, RUNS_DIR
from safe.data import PolyU
from safe.metrics import METRICS, angular_error, five_metrics
from safe.model import load_checkpoint


@torch.no_grad()
def predict(model, data, indices, batch_size=64):
    """Predicted illuminants (n,3) float32 for the images `indices`.  Other batch sizes change the last float bits."""
    out = []
    for i in range(0, len(indices), batch_size):
        b = data.batch(torch.as_tensor(indices[i:i + batch_size]))
        out.append(model(b['px'], b['scene_desc'], b['modulation'], b['specular'])['pred'].cpu().numpy())
    return np.concatenate(out)


def cross_validate(models, data):
    """models[f] = model trained without fold f -> predictions (N,3) for the whole dataset."""
    preds = np.zeros_like(data.labels_np)
    for f, model in enumerate(models):
        preds[data.folds[f]] = predict(model, data, data.folds[f])
    return preds


def print_table(rows):
    """rows: list of (seed, metrics dict); prints them and their mean, which names the seeds it covers."""
    print(f'{"":>10}' + ''.join(f'{k:>10}' for k in METRICS))
    for seed, m in rows:
        print(f'{f"seed {seed}":>10}' + ''.join(f'{m[k]:>10.4f}' for k in METRICS))
    mean = {k: np.mean([m[k] for _, m in rows]) for k in METRICS}
    seeds = ', '.join(str(seed) for seed, _ in rows)
    print(f'{"mean":>10}' + ''.join(f'{mean[k]:>10.4f}' for k in METRICS) + f'   (seed{"s" * (len(rows) > 1)} {seeds})')


def dir_seed(d):
    """The seed of a run directory named s<seed>, else None."""
    m = re.fullmatch(r's(\d+)', d.name)
    return int(m[1]) if m else None


def find_runs(runs, stage):
    """-> [checkpoints of folds 0, 1, 2] of `runs` itself if it holds them, else of each complete s<seed>/ in it.
    Exits if two of those directories give the same seed."""
    def ckpts(d):
        return [d / f'stage{stage}_fold{f}.pt' for f in range(N_FOLDS)]
    if all(p.exists() for p in ckpts(runs)):
        return [ckpts(runs)]
    found, seen = [], {}
    for d in sorted(d for d in runs.glob('*') if d.is_dir()):
        seed = dir_seed(d)
        if seed is None:
            print(f'skipping {d.name}: not named s<seed>', flush=True)
            continue
        if seed in seen:
            raise SystemExit(f'{seen[seed]} and {d.name} in {runs} are both seed {seed}: keep one of them')
        seen[seed] = d.name
        missing = [p.name for p in ckpts(d) if not p.exists()]
        if missing:
            print(f'skipping {d.name}: missing {", ".join(missing)}', flush=True)
        else:
            found.append(ckpts(d))
    return found


def run_seed(ckpts, stage):
    """The seed of a run.  Exits unless file f holds the stage's fold-f model, all of one seed (that of the
    directory, if it is named s<seed>)."""
    meta = [torch.load(p, map_location='cpu', weights_only=True) for p in ckpts]
    seed = dir_seed(ckpts[0].parent.absolute())
    if seed is None:
        seed = meta[0]['seed']
    for f, (p, m) in enumerate(zip(ckpts, meta)):
        if (m['stage'], m['seed'], m['fold']) != (stage, seed, f):
            raise SystemExit(f'{p} holds the stage {m["stage"]} seed {m["seed"]} fold {m["fold"]} model, '
                             f'expected stage {stage} seed {seed} fold {f}')
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, choices=(1, 2), default=2, help='which stage\'s checkpoints (default 2)')
    ap.add_argument('--runs', type=Path, default=RUNS_DIR,
                    help='directory of s<seed>/ run directories, or one run directory (default runs/)')
    args = ap.parse_args()
    runs = find_runs(args.runs, args.stage)      # found and checked before the 4 GB cache is loaded
    if not runs:
        raise SystemExit(f'no stage{args.stage}_fold0..{N_FOLDS - 1}.pt in {args.runs} '
                         'or in an s<seed>/ sub-directory of it')
    seeds = [run_seed(ckpts, args.stage) for ckpts in runs]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = PolyU(device)
    rows = []
    for seed, ckpts in zip(seeds, runs):
        models = [load_checkpoint(p, device, data.heldout_ids(f)) for f, p in enumerate(ckpts)]
        t0 = time.time()
        preds = cross_validate(models, data)
        rows.append((seed, five_metrics(angular_error(preds, data.labels_np))))
        print(f'seed {seed}: {len(preds)} images in {time.time() - t0:.1f}s', flush=True)
    print(f'\nPolyU-v2, SAFE stage {args.stage}, 3-fold cross-validation (degrees)')
    print('epoch selection and scoring both use the held-out fold (CLCC protocol)')
    print_table(rows)


if __name__ == '__main__':
    main()
