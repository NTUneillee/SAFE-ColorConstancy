"""3-fold evaluation: every image is predicted by the model of the fold that held it out.

    python -m inference.evaluate --stage 2 --runs checkpoints     # five metrics per seed and their mean; default --runs is runs/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from safe.config import N_FOLDS, RUNS_DIR, SEEDS
from safe.data import PolyU
from safe.metrics import METRICS, angular_error, five_metrics
from safe.model import load_checkpoint


@torch.no_grad()
def predict(model, data, indices, batch_size=64):
    """Predicted illuminants (n,3) float32 for the images `indices`.  Other batch sizes change the last float bits."""
    out = []
    for i in range(0, len(indices), batch_size):
        b = data.batch(torch.as_tensor(indices[i:i + batch_size]))
        out.append(model(b['px'], b['routing'], b['gate'], b['spec'])['pred'].cpu().numpy())
    return np.concatenate(out)


def cross_validate(models, data):
    """models[f] = model trained without fold f -> predictions (N,3) for the whole dataset."""
    preds = np.zeros_like(data.labels_np)
    for f, model in enumerate(models):
        preds[data.folds[f]] = predict(model, data, data.folds[f])
    return preds


def print_table(rows):
    """rows: list of (name, metrics dict); prints them and their mean."""
    rows = rows + [('mean', {k: np.mean([m[k] for _, m in rows]) for k in METRICS})]
    print(f'{"":>10}' + ''.join(f'{k:>10}' for k in METRICS))
    for name, m in rows:
        print(f'{name:>10}' + ''.join(f'{m[k]:>10.4f}' for k in METRICS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, choices=(1, 2), default=2)
    ap.add_argument('--runs', type=Path, default=RUNS_DIR)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = PolyU(device)
    rows = []
    for seed in SEEDS:
        run = a.runs / f's{seed}'
        if not all((run / f'stage{a.stage}_fold{f}.pt').exists() for f in range(N_FOLDS)):
            continue
        models = [load_checkpoint(run / f'stage{a.stage}_fold{f}.pt', device) for f in range(N_FOLDS)]
        t0 = time.time()
        preds = cross_validate(models, data)
        rows.append((f'seed {seed}', five_metrics(angular_error(preds, data.labels_np))))
        print(f'seed {seed}: {len(preds)} images in {time.time() - t0:.1f}s')
    assert rows, f'no complete stage-{a.stage} run under {a.runs}'
    print(f'\nPolyU-v2, SAFE stage {a.stage}, 3-fold cross-validation (degrees)')
    print_table(rows)


if __name__ == '__main__':
    main()
