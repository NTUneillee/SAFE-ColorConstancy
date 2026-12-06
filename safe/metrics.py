"""Angular error and the five standard colour-constancy metrics."""
import numpy as np


def angular_error(pred, gt):
    """Degrees between (N,3) arrays, in float64.  The cosine is clipped at 1 - 1e-7, so no error is below about
    0.0256 degrees (identical vectors give 0.0256, not 0).  Kept: the reported results use this convention."""
    p, g = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-9)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)
    return np.degrees(np.arccos((p * g).sum(-1).clip(-1 + 1e-7, 1 - 1e-7)))


def five_metrics(err):
    e = np.sort(np.asarray(err, np.float64))
    if len(e) < 4:
        raise ValueError(f'five_metrics needs at least 4 errors, got {len(e)}')
    q = len(e) // 4     # best / worst 25% = mean of the floor(n/4) extremes
    med = np.median(e)
    return dict(mean=e.mean(), median=med, trimean=(np.percentile(e, 25) + 2 * med + np.percentile(e, 75)) / 4,
                best_25=e[:q].mean(), worst_25=e[-q:].mean())


METRICS = ('mean', 'median', 'trimean', 'best_25', 'worst_25')
