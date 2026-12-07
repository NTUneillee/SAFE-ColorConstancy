"""Train SAFE on PolyU-v2, one model per held-out fold.

    python -m training.train --stage 1 --seed 200     # from scratch                -> runs/s200/stage1_fold{0,1,2}.pt
    python -m training.train --stage 2 --seed 200     # from the Stage-1 models     -> runs/s200/stage2_fold{0,1,2}.pt

Three-fold cross-validation, following the training protocol of CLCC (Lo et al., "CLCC: Contrastive Learning for
Color Constancy", CVPR 2021; https://github.com/chang810249/CLCC-CVPR21).
Each epoch is validated on the held-out fold; the best epoch is kept and training stops after PATIENCE
epochs without a > 0.01 degree improvement.  The held-out fold therefore both selects the epoch and scores the
model (inference/evaluate.py): there is no separate validation split in this protocol.
Every checkpoint records the ids of its held-out images (heldout_ids); Stage 2 and inference/evaluate.py refuse a
checkpoint whose held-out images are not the cache's images of its fold.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader

from safe.config import N_FOLDS, RUNS_DIR
from safe.data import PolyU, float_tensors
from safe.model import SAFE, check_heldout, check_keys

from .augment import AugDraws, apply_aug, load_aug, train_indices
from .config import AUX_WEIGHT, BETAS, ENTROPY_WEIGHT, MAX_EPOCHS, PATIENCE, SRM_CLIP, STAGE


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def angular_error_torch(pred, gt):
    p = pred / (pred.norm(dim=-1, keepdim=True) + 1e-9)
    g = gt / (gt.norm(dim=-1, keepdim=True) + 1e-9)
    return torch.rad2deg(torch.acos((p * g).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7)))


def loss_fn(model, out, batch, hp):
    target, alpha = batch['target'], out['alpha']
    nc = alpha.size(1)
    entropy = -(alpha * (alpha + 1e-12).log()).sum(-1).mean()
    loss = angular_error_torch(out['pred'], target).mean() + ENTROPY_WEIGHT * entropy
    # auxiliary loss: angular error of every usable candidate
    cand_err = angular_error_torch(out['cands'].reshape(-1, 3), target.repeat_interleave(nc, 0)).view(-1, nc)
    loss = loss + AUX_WEIGHT * ((cand_err * out['mask']).sum() / out['mask'].sum().clamp_min(1))
    if 'consistency_weight' in hp:      # Stage 2: consistency of w under multiplicative pixel noise
        px = batch['px']
        noisy = (px * (1.0 + torch.randn_like(px) * hp['consistency_noise_std'])).clamp_min(0.0)
        loss = loss + hp['consistency_weight'] * F.mse_loss(out['w'], model.lcs(batch['scene_desc'], noisy))
    return loss


def param_groups(model):
    """Parameter lists of the network, the LCS and the scene reading module (SRM).  The order inside a list is the
    summation order of the gradient-norm clipping: kept so that training reproduces the released checkpoints
    bit for bit."""
    net = [*model.input_proj.parameters(), *model.norm0.parameters(), *model.blocks.parameters(),
           *model.output.parameters()]
    if model.stage == 1:
        net = [model.refine_alpha, *net, *model.refine.parameters()]
    return (net + [model.conf_log_temperature, *model.conf.parameters()], list(model.lcs.parameters()),
            [model.srm_theta, model.srm_b, model.srm_a])


@torch.no_grad()
def validate(model, data, loader):
    model.eval()
    errs = []
    for idx in loader:
        b = data.batch(idx)
        pred = model(b['px'], b['scene_desc'], b['modulation'], b['specular'])['pred']
        errs.append(angular_error_torch(pred, b['illum']).cpu().numpy())
    return float(np.mean(np.concatenate(errs).astype(np.float64)))


def train_fold(stage, seed, fold, data, out_dir, max_epochs):
    hp = STAGE[stage]
    device = data.device
    aug = load_aug(data, fold)
    seed_everything(seed + fold)
    model = SAFE(stage, hp['dropout']).to(device)
    if stage == 2:      # Stage-1 estimator, confidence head and SRM; LCS predictor prior = Stage-1 global logits
        path = out_dir / f'stage1_fold{fold}.pt'
        s1 = torch.load(path, map_location=device, weights_only=True)['state_dict']
        kept = {k: v for k, v in s1.items() if not k.startswith(('refine', 'lcs.'))}
        missing, unexpected = model.load_state_dict(kept, strict=False)
        missing = [k for k in missing if not k.startswith('lcs.')] + [k for k in ['lcs.global_logits'] if k not in s1]
        check_keys(path, 1, missing, unexpected)
        with torch.no_grad():
            model.lcs.global_logits.copy_(s1['lcs.global_logits'])

    # The DataLoaders only deliver indices (the pixels are held in `data`).  Their worker layout is part of the random
    # stream: kept so that training reproduces the released checkpoints bit for bit.
    workers = dict(num_workers=hp['workers'], persistent_workers=stage == 1)
    draws = AugDraws(train_indices(data.folds, fold), hp['aug_prob'], seed + fold * 1000 + hp['aug_seed_offset'])
    train_loader = DataLoader(draws, batch_size=hp['batch_size'], shuffle=True, drop_last=True, **workers)
    if len(train_loader) == 0:
        raise SystemExit(f'fold {fold}: {len(draws)} training samples do not fill one batch of {hp["batch_size"]}')
    val_loader = DataLoader(data.folds[fold].tolist(), batch_size=hp['batch_size'], **workers)

    net, lcs, srm = param_groups(model)
    opt = AdamW([{'params': net, 'lr': hp['lr']}, {'params': lcs, 'lr': hp['lcs_lr']},
                 {'params': srm, 'lr': hp['srm_lr'], 'weight_decay': 0.0}],
                betas=BETAS, weight_decay=hp['weight_decay'])
    sched = (LinearLR(opt, start_factor=1.0, end_factor=hp['lr_end_factor'], total_iters=MAX_EPOCHS) if stage == 1 else
             CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=hp['lr'] * hp['lr_end_factor']))

    best, best_epoch, best_state, bad, t0 = float('inf'), 0, None, 0, time.time()
    with (out_dir / f'stage{stage}_fold{fold}.log').open('w') as log:
        for epoch in range(1, max_epochs + 1):
            model.train()
            warmup = epoch <= hp['srm_warmup']      # SRM stays at identity while the estimator forms
            model.srm_track_stats = not warmup
            for idx, k in train_loader:
                batch = apply_aug(data.batch(idx), idx, k, aug)
                opt.zero_grad()
                loss = loss_fn(model, model(batch['px'], batch['scene_desc'], batch['modulation'],
                                            batch['specular']), batch, hp)
                loss.backward()
                if warmup:
                    for p in srm:
                        p.grad = None
                torch.nn.utils.clip_grad_norm_(net, hp['grad_clip'])
                torch.nn.utils.clip_grad_norm_(srm, SRM_CLIP)
                torch.nn.utils.clip_grad_norm_(lcs, hp['grad_clip'])
                opt.step()
            sched.step()

            val = validate(model, data, val_loader)
            bad = 0 if val < best - 0.01 else bad + 1
            if val < best:
                best, best_epoch = val, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            line = json.dumps(dict(epoch=epoch, val=val, best=best, best_epoch=best_epoch,
                                   steps=len(train_loader), seconds=round(time.time() - t0, 1)))
            log.write(line + '\n')
            log.flush()
            if epoch == 1 or epoch % 10 == 0:
                print(f'  stage {stage} seed {seed} fold {fold}: {line}', flush=True)
            if bad >= PATIENCE:
                break
    torch.save(dict(stage=stage, seed=seed, fold=fold, val=best, epoch=best_epoch, heldout_ids=data.heldout_ids(fold),
                    state_dict=best_state), out_dir / f'stage{stage}_fold{fold}.pt')
    print(f'stage {stage} seed {seed} fold {fold}: best {best:.4f} deg @ epoch {best_epoch} of {epoch} '
          f'({(time.time() - t0) / 60:.1f} min)', flush=True)


def fold_list(text):
    """argparse type: '0,2' -> [0, 2]."""
    folds = [int(f) for f in text.split(',')]
    if not set(folds) <= set(range(N_FOLDS)):
        raise ValueError(text)
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, choices=(1, 2), required=True,
                    help='1: from scratch; 2: from stage1_fold<f>.pt of the same run directory')
    ap.add_argument('--seed', type=int, default=200, help='the released models use 200, 201, 202')
    ap.add_argument('--folds', type=fold_list, default='0,1,2',
                    help='held-out folds to train, comma-separated (default 0,1,2)')
    ap.add_argument('--out', type=Path, default=None, help='run directory (default runs/s<seed>)')
    ap.add_argument('--max-epochs', type=int, default=MAX_EPOCHS, help='smaller values are for smoke tests only')
    args = ap.parse_args()
    if args.max_epochs < 1:
        ap.error('--max-epochs must be at least 1')
    out_dir = args.out or RUNS_DIR / f's{args.seed}'
    stage1 = {}
    for fold in args.folds if args.stage == 2 else ():      # before the 4 GB cache is loaded and anything is written
        path = out_dir / f'stage1_fold{fold}.pt'
        if not path.exists():
            raise SystemExit(f'Stage 2 starts from {path}, which does not exist: train Stage 1 first')
        ck = stage1[path] = torch.load(path, map_location='cpu', weights_only=True)
        if (ck['stage'], ck['seed'], ck['fold']) != (1, args.seed, fold):
            raise SystemExit(f'{path} holds the stage {ck["stage"]} seed {ck["seed"]} fold {ck["fold"]} model, '
                             f'expected stage 1 seed {args.seed} fold {fold}')
    out_dir.mkdir(parents=True, exist_ok=True)
    data = PolyU(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    for path, ck in stage1.items():      # and their held-out images, before any fold is trained
        check_heldout(path, ck, data.heldout_ids(ck['fold']))
    # training-only arrays: validation label and loss target (row by row: a vectorised division rounds differently).
    # The target is sum-normalised here, norm-normalised in augment.py: the angular loss ignores scale; both kept.
    labels = torch.from_numpy(data.labels_np)
    target = torch.stack([v / (v.sum() + 1e-9) for v in labels])
    data.arrays.update(float_tensors(data.device, illum=labels, target=target))
    for fold in args.folds:
        train_fold(args.stage, args.seed, fold, data, out_dir, args.max_epochs)


if __name__ == '__main__':
    main()
