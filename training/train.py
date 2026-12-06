"""Train SAFE on PolyU-v2, one model per held-out fold.

    python -m training.train --stage 1 --seed 200     # from scratch                    -> runs/s200/stage1_fold{0,1,2}.pt
    python -m training.train --stage 2 --seed 200     # starts from the Stage-1 models  -> runs/s200/stage2_fold{0,1,2}.pt

Three-fold cross-validation, following the training protocol of CLCC (Lo et al., "CLCC: Contrastive Learning for
Color Constancy", CVPR 2021; https://github.com/chang810249/CLCC-CVPR21).
Each epoch is validated on the held-out fold; the best epoch is kept and training stops after PATIENCE
epochs without a > 0.01 degree improvement.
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

from safe.config import RUNS_DIR
from safe.data import PolyU
from safe.metrics import angular_error_torch
from safe.model import SAFE

from .augment import AugDraws, apply_aug, load_aug, train_indices
from .config import AUX_WEIGHT, BETAS, ENTROPY_WEIGHT, MAX_EPOCHS, PATIENCE, SRM_CLIP, STAGE


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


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
        loss = loss + hp['consistency_weight'] * F.mse_loss(out['w'], model.lcs(batch['routing'], noisy))
    return loss


def param_groups(model):
    """(network, LCS, SRM-E) parameter lists.  The order inside a list is the summation order of the
    gradient-norm clipping: kept so that training reproduces the released checkpoints bit for bit."""
    net = [*model.input_proj.parameters(), *model.norm0.parameters(), *model.blocks.parameters(), *model.output.parameters()]
    if model.stage == 1:
        net = [model.refine_alpha, *net, *model.refine.parameters()]
    return (net + [model.conf_logT, *model.conf.parameters()], list(model.lcs.parameters()),
            [model.srm_theta, model.srm_b, model.srm_a])


@torch.no_grad()
def validate(model, data, loader):
    model.eval()
    errs = []
    for idx in loader:
        b = data.batch(idx)
        errs.append(angular_error_torch(model(b['px'], b['routing'], b['gate'], b['spec'])['pred'], b['illum']).cpu().numpy())
    return float(np.mean(np.concatenate(errs).astype(np.float64)))


def train_fold(stage, seed, fold, data, out_dir, max_epochs):
    hp = STAGE[stage]
    device = data.device
    aug = load_aug(data, fold)
    seed_everything(seed + fold)
    model = SAFE(stage, hp['dropout']).to(device)
    if stage == 2:      # Stage-1 estimator, confidence head and SRM-E; the new LCS starts from the Stage-1 global axis
        s1 = torch.load(out_dir / f'stage1_fold{fold}.pt', map_location=device, weights_only=True)['state_dict']
        missing, unexpected = model.load_state_dict({k: v for k, v in s1.items() if not k.startswith(('refine', 'lcs.'))}, strict=False)
        assert not unexpected and all(k.startswith('lcs.') for k in missing), (missing, unexpected)
        with torch.no_grad():
            model.lcs.global_logits.copy_(s1['lcs.raw_logits_global'])

    # The DataLoaders only deliver indices (pixels live in `data`).  Their worker layout is part of the random
    # stream: kept so that training reproduces the released checkpoints bit for bit.
    workers = dict(num_workers=hp['workers'], persistent_workers=stage == 1)
    train_loader = DataLoader(AugDraws(train_indices(data.folds, fold), hp['aug_prob'], seed + fold * 1000 + hp['aug_seed_offset']),
                              batch_size=hp['batch_size'], shuffle=True, drop_last=True, **workers)
    val_loader = DataLoader(data.folds[fold].tolist(), batch_size=hp['batch_size'], **workers)

    net, lcs, srm = param_groups(model)
    opt = AdamW([{'params': net, 'lr': hp['lr']}, {'params': lcs, 'lr': hp['lcs_lr']},
                 {'params': srm, 'lr': hp['srm_lr'], 'weight_decay': 0.0}], betas=BETAS, weight_decay=hp['weight_decay'])
    sched = (LinearLR(opt, start_factor=1.0, end_factor=hp['lr_end_factor'], total_iters=MAX_EPOCHS) if stage == 1 else
             CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=hp['lr'] * hp['lr_end_factor']))

    best, best_epoch, best_state, bad, t0 = float('inf'), 0, None, 0, time.time()
    log = (out_dir / f'stage{stage}_fold{fold}.log').open('w')
    for epoch in range(1, max_epochs + 1):
        model.train()
        warmup = epoch <= hp['srm_warmup']      # SRM-E stays at identity while the estimator forms
        model.srm_live = not warmup
        for idx, k in train_loader:
            batch = apply_aug(data.batch(idx), idx, k, aug)
            opt.zero_grad()
            loss = loss_fn(model, model(batch['px'], batch['routing'], batch['gate'], batch['spec']), batch, hp)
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
        line = json.dumps(dict(epoch=epoch, val=val, best=best, best_epoch=best_epoch, seconds=round(time.time() - t0, 1)))
        log.write(line + '\n'); log.flush()
        if epoch == 1 or epoch % 10 == 0:
            print(f'  stage {stage} seed {seed} fold {fold}: {line}', flush=True)
        if bad >= PATIENCE:
            break
    torch.save(dict(stage=stage, seed=seed, fold=fold, val=best, epoch=best_epoch, state_dict=best_state),
               out_dir / f'stage{stage}_fold{fold}.pt')
    print(f'stage {stage} seed {seed} fold {fold}: best {best:.4f} deg @ epoch {best_epoch} of {epoch} ({(time.time() - t0) / 60:.1f} min)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, choices=(1, 2), required=True)
    ap.add_argument('--seed', type=int, default=200)
    ap.add_argument('--folds', default='0,1,2')
    ap.add_argument('--out', type=Path, default=None, help='run directory (default runs/s<seed>)')
    ap.add_argument('--max-epochs', type=int, default=MAX_EPOCHS, help='smaller values are for smoke tests only')
    a = ap.parse_args()
    out_dir = a.out or RUNS_DIR / f's{a.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    data = PolyU(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    for fold in map(int, a.folds.split(',')):
        train_fold(a.stage, a.seed, fold, data, out_dir, a.max_epochs)


if __name__ == '__main__':
    main()
