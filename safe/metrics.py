"""Angular error and the five standard colour-constancy metrics."""
import numpy as np
import torch


def angular_error(pred, gt):
    """Degrees between (N,3) arrays, in float64."""
    p, g = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-9)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)
    return np.degrees(np.arccos((p * g).sum(-1).clip(-1 + 1e-7, 1 - 1e-7)))


def angular_error_torch(pred, gt):
    p = pred / (pred.norm(dim=-1, keepdim=True) + 1e-9)
    g = gt / (gt.norm(dim=-1, keepdim=True) + 1e-9)
    return torch.rad2deg(torch.acos((p * g).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7)))


def five_metrics(err):
    e = np.sort(np.asarray(err, np.float64))
    q = len(e) // 4     # best / worst 25% = mean of the floor(n/4) extremes
    med = np.median(e)
    return dict(mean=e.mean(), median=med, trimean=(np.percentile(e, 25) + 2 * med + np.percentile(e, 75)) / 4,
                best_25=e[:q].mean(), worst_25=e[-q:].mean())


METRICS = ('mean', 'median', 'trimean', 'best_25', 'worst_25')
