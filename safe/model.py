"""SAFE model: color axis (LCS), per-candidate estimator, scene reading module (SRM), confidence pooling."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CACHE_DIR, HIDDEN, LAYERS, LCS_TAU, SCALES, SRM_RADII, SRM_STRIDE
from .features import illum_features


class CoarseLCS(nn.Module):
    """Stage-1 color axis: global logits + zero-initialised residual MLP of the 8-D scene descriptor."""

    def __init__(self, tau):
        super().__init__()
        self.tau = tau
        self.global_logits = nn.Parameter(torch.zeros(3))
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 3)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, scene, pixels=None):
        return F.softmax((self.global_logits + self.fc2(F.gelu(self.fc1(scene)))) / self.tau, dim=-1)


class LCSPredictor(nn.Module):
    """Stage-2 color axis: scene descriptor + a small CNN on the 32x32 downsampled image."""

    def __init__(self, tau):
        super().__init__()
        self.tau = tau
        self.cnn = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(40, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
        self.global_logits = nn.Parameter(torch.zeros(3))

    def forward(self, scene, pixels):
        x = torch.cat([scene, self.cnn(F.adaptive_avg_pool2d(pixels, 32))], -1)
        return F.softmax((self.global_logits + self.mlp(x)) / self.tau, dim=-1)


def split_tiles(px, g):
    """(B,3,H,W) -> (B*g*g, 3, H/g, W/g), row-major."""
    B, C, H, W = px.shape
    h, w = H // g, W // g
    return px.view(B, C, g, h, g, w).permute(0, 2, 4, 1, 3, 5).contiguous().view(B * g * g, C, h, w)


def usable(tiles):
    """True where a tile has > 1% non-black pixels and is not constant (constant tiles carry no evidence)."""
    return ((tiles.sum(1) > 1e-6).float().mean((1, 2)) > 0.01) & (tiles.flatten(1).std(1) > 1e-6)


def _finite_grad(t):
    """Zero the non-finite gradients arriving at t: a constant tile or image has an undefined feature gradient."""
    if t.requires_grad:
        t.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return t


def log_chroma(rgb):
    """(...,3) RGB -> (...,2) = [log G/R, log G/B]."""
    c = rgb.clamp_min(1e-6)
    return torch.stack([torch.log(c[..., 1] / c[..., 0]), torch.log(c[..., 1] / c[..., 2])], -1)


def unit_rgb(lc):
    """Inverse of log_chroma, unit norm."""
    c = torch.stack([torch.exp(-lc[..., 0]), torch.ones_like(lc[..., 0]), torch.exp(-lc[..., 1])], -1)
    return c / c.norm(dim=-1, keepdim=True)


@torch.no_grad()
def scene_evidence(px):
    """Label-free scene evidence, (B,3,H,W) -> uv (B,P,2) log-chroma of the evidence pixels, ok (B,P) validity,
    dominant (B,2) dominant log-chroma, monotony (B,2) = [mass within 0.20 of the dominant log-chroma, entropy of
    the 64x64 histogram].
    Valid = not black (min > 1e-4) and not clipped (max < 0.95); u = log g/r in [-1, 2], v = log g/b in [-0.5, 2.5]."""
    x = F.avg_pool2d(px, 4).double()
    B = x.size(0)
    okm = (x.amin(1) > 1e-4) & (x.amax(1) < 0.95)
    c = x.clamp_min(1e-4)
    um, vm = torch.log(c[:, 1] / c[:, 0]), torch.log(c[:, 1] / c[:, 2])
    u, v, ok = um.flatten(1), vm.flatten(1), okm.flatten(1)
    okf = ok.double()
    n = okf.sum(1)

    def hist(nb):
        iu = ((u + 1.0) / 3.0 * nb).long().clamp(0, nb - 1)
        iv = ((v + 0.5) / 3.0 * nb).long().clamp(0, nb - 1)
        return x.new_zeros(B, nb * nb).scatter_add_(1, iu * nb + iv, okf)

    def dist(cu, cv):
        return ((u - cu[:, None]).pow(2) + (v - cv[:, None]).pow(2)).sqrt()

    # dominant log-chroma = peak of the 0.05-bin histogram (3x3 box sum), refined to the mean of the pixels within 0.10
    k = F.avg_pool2d(hist(60).view(B, 1, 60, 60), 3, 1, 1, divisor_override=1).flatten(1).argmax(1)
    cu = -1.0 + (torch.div(k, 60, rounding_mode='floor').double() + 0.5) * 0.05
    cv = -0.5 + ((k % 60).double() + 0.5) * 0.05
    near = (dist(cu, cv) < 0.10) & ok
    n_near = near.double().sum(1)
    refine = n_near > 10
    cu = torch.where(refine, (u * near).sum(1) / n_near.clamp_min(1), cu)
    cv = torch.where(refine, (v * near).sum(1) / n_near.clamp_min(1), cv)
    dom20 = ((dist(cu, cv) < 0.20) & ok).double().sum(1) / n.clamp_min(1)
    pr = hist(64) / n.clamp_min(1).unsqueeze(1)
    entropy = -(pr * pr.clamp_min(1e-300).log()).sum(1)
    good = (n >= 50).double().unsqueeze(1)                    # degenerate image -> zeros
    s = SRM_STRIDE
    uv = torch.stack([um[:, ::s, ::s].flatten(1), vm[:, ::s, ::s].flatten(1)], -1).float()
    return (uv, okm[:, ::s, ::s].flatten(1), (torch.stack([cu, cv], -1) * good).float(),
            (torch.stack([dom20, entropy], -1) * good).float())


@torch.no_grad()
def support(lc, uv, ok):
    """White-point hypotheses lc (B,nc,2) -> mean shift (B,nc,3,2): centroid of the scene pixels within R of lc,
    minus lc; support (B,nc,3): fraction of the scene pixels within R; for R in SRM_RADII."""
    okf = ok.float().unsqueeze(1)
    n = ok.float().sum(1).view(-1, 1)
    has_pixels = (n >= 10).float()
    d = uv.unsqueeze(1) - lc.unsqueeze(2)
    dist = d.pow(2).sum(-1).sqrt()
    shifts, sup = [], []
    for r in SRM_RADII:
        w = (dist < r).float() * okf
        m = w.sum(-1)
        shifts.append((d * w.unsqueeze(-1)).sum(2) / m.clamp_min(1).unsqueeze(-1) * has_pixels.unsqueeze(-1))
        sup.append(m / n.clamp_min(1) * has_pixels)
    return torch.stack(shifts, 2), torch.stack(sup, 2)


class SAFE(nn.Module):
    """stage 1: CoarseLCS color axis + refinement head; stage 2: LCSPredictor color axis."""

    def __init__(self, stage, dropout=0.0):
        super().__init__()
        self.stage = stage
        # The creation order below fixes the random stream.  The `unused_linear` layers are created and discarded at
        # once: they only advance the random stream, so that training reproduces the released checkpoints bit for bit.
        unused_linear = nn.Linear
        if stage == 1:
            self.lcs = CoarseLCS(LCS_TAU[1])
        unused_linear(4, 4)
        unused_linear(4, 24)
        unused_linear(28, HIDDEN)
        self.norm0 = nn.LayerNorm(HIDDEN)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.LayerNorm(HIDDEN), nn.Dropout(dropout))
            for _ in range(LAYERS))
        self.output = nn.Linear(HIDDEN, 3)
        if stage == 1:
            unused_linear(28, 16)
            refine_out = nn.Linear(16, 3)
            unused_linear(16, 16)
            unused_linear(16, 48)
        self.input_proj = nn.Linear(24, HIDDEN)
        if stage == 1:
            self.refine = nn.Sequential(nn.Linear(24, 16), nn.GELU(), refine_out)
            self.refine_alpha = nn.Parameter(torch.full((1,), 0.1))
        # confidence head on [candidate hidden state, candidate modulation features]; zero-init = uniform pooling
        self.conf = nn.Sequential(nn.Linear(HIDDEN + 4, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.conf[2].weight)
        nn.init.zeros_(self.conf[2].bias)
        self.conf_log_temperature = nn.Parameter(torch.zeros(()))
        # SRM: 10 scalars (zeros = identity) and the standardisers of its evidence features z (per candidate) and
        # monotony features q (per image)
        self.srm_theta = nn.Parameter(torch.zeros(3))
        self.srm_b = nn.Parameter(torch.zeros(3))
        self.srm_a = nn.Parameter(torch.zeros(4))
        for name, v in (('srm_z_mu', torch.zeros(3)), ('srm_z_sd', torch.ones(3)), ('srm_q_mu', torch.zeros(3)),
                        ('srm_q_sd', torch.ones(3)), ('srm_num_updates', torch.zeros(()))):
            self.register_buffer(name, v)
        self.srm_track_stats = True   # False: training does not update the standardisers (Stage-1 warm-up)
        if stage == 2:
            self.lcs = LCSPredictor(LCS_TAU[2])

    def estimate(self, feats):
        """24-D features (n,24) -> raw illuminant estimate (n,3), hidden state (n,HIDDEN)."""
        h = self.norm0(F.gelu(self.input_proj(feats)))
        for blk in self.blocks:
            h = h + blk(h)
        e = self.output(h)
        if self.stage == 1:
            e = e + self.refine_alpha * self.refine(feats)
        return e, h

    def forward(self, px, scene_desc, modulation, specular):
        """px (B,3,H,W), scene_desc (B,8), modulation (B,85,4), specular (B,85,2); candidate 0 is the full
        image.  Returns dict(pred (B,3), alpha (B,85), cands (B,85,3) unit estimates before SRM, mask (B,85),
        w (B,3))."""
        B = px.size(0)
        w = _finite_grad(self.lcs(scene_desc, px))      # a constant image must not poison the LCS

        def full():
            e, h = self.estimate(illum_features(px, specular[:, 0], w))
            return e.unsqueeze(1), h.unsqueeze(1), torch.ones(B, 1, dtype=torch.bool, device=px.device)

        def tiles():
            feats, mask, off = [], [], 1
            for s in SCALES:
                n = s * s
                t = split_tiles(px, s)
                feats.append(illum_features(t, specular[:, off:off + n].reshape(B * n, 2),
                                            _finite_grad(w.repeat_interleave(n, 0))).view(B, n, -1))
                mask.append(usable(t).view(B, n))
                off += n
            feats = torch.cat(feats, 1)
            e, h = self.estimate(feats.reshape(-1, feats.size(-1)))
            return e.view(B, -1, 3), h.view(B, -1, h.size(-1)), torch.cat(mask, 1)

        # Stage 1 runs the tiles first, Stage 2 the full image first: the order fixes the dropout stream.
        if self.stage == 1:
            t = tiles()
            f = full()
        else:
            f = full()
            t = tiles()
        est, hid, mask = (torch.cat(x, 1) for x in zip(f, t))
        cands = est / (est.norm(dim=-1, keepdim=True) + 1e-9)
        alpha, refined = self.srm_modulate(px, cands, hid, modulation, mask)
        return dict(pred=(alpha.unsqueeze(-1) * refined).sum(1), alpha=alpha, cands=cands, mask=mask, w=w)

    def srm_modulate(self, px, unit, hid, modulation, mask):
        """Confidence logits modulated by the scene reading module (SRM).  unit (B,85,3) candidate estimates,
        hid (B,85,HIDDEN), modulation (B,85,4), mask (B,85) -> pooling weights alpha (B,85) from the
        SRM-re-weighted logits, SRM-refined candidates (B,85,3)."""
        B = unit.size(0)
        logits = (self.conf(torch.cat([hid, modulation], -1)).squeeze(-1)
                  / self.conf_log_temperature.exp().clamp(0.2, 2.0))
        alpha0 = F.softmax(logits.masked_fill(~mask, -1e4), dim=-1)
        uv, ok, dominant, monotony = scene_evidence(px)
        lc = log_chroma(unit)
        lc_d = lc.detach()
        mean_shift, sup = support(lc_d, uv, ok)
        z = torch.cat([sup[..., :2], (lc_d - dominant.unsqueeze(1)).norm(dim=-1, keepdim=True)], -1)
        pooled = log_chroma((alpha0.detach().unsqueeze(-1) * unit.detach()).sum(1))      # first-pass pooled estimate
        q = torch.cat([monotony, (pooled - dominant).norm(dim=-1, keepdim=True)], -1)
        if self.training and self.srm_track_stats:
            self._update_standardisers(z[mask], q)
        logit_shift = (((z - self.srm_z_mu) / self.srm_z_sd).clamp(-10.0, 10.0) * self.srm_theta).sum(-1)
        alpha = F.softmax((logits + logit_shift).masked_fill(~mask, -1e4), dim=-1)
        gamma = torch.sigmoid(self.srm_a[0] + ((q - self.srm_q_mu) / self.srm_q_sd).clamp(-10.0, 10.0) @ self.srm_a[1:])
        corr = gamma.view(B, 1, 1) * (mean_shift * self.srm_b.view(1, 1, 3, 1)).sum(2)
        return alpha, unit + (unit_rgb(lc + corr) - unit_rgb(lc))

    @torch.no_grad()
    def _update_standardisers(self, z, q):
        """The first training batch sets the statistics, later batches update an EMA (momentum 0.05)."""
        mom = 1.0 if float(self.srm_num_updates) == 0 else 0.05
        for mu, sd, x in ((self.srm_z_mu, self.srm_z_sd, z), (self.srm_q_mu, self.srm_q_sd, q)):
            mu.lerp_(x.mean(0), mom)
            sd.lerp_(x.std(0, unbiased=False) + 1e-9, mom)
        self.srm_num_updates += 1


def check_heldout(path, ck, ids):
    """Exit unless checkpoint `ck`, read from `path`, records exactly the images `ids` (its fold of the cache) as held
    out in training: otherwise its model may have been trained on images it is about to be scored on."""
    if 'heldout_ids' not in ck:
        raise SystemExit(f'{path} does not record its held-out images (written by an earlier version of this code): '
                         'use the checkpoints shipped with this version, or retrain')
    if set(ck['heldout_ids']) != set(ids):
        raise SystemExit(f'{path} held out other images than fold {ck["fold"]} of the cache in {CACHE_DIR}: it was '
                         'trained with a cache of another dataset or image order')


def check_keys(path, stage, missing, unexpected):
    """Exit, in one line, if the state_dict of checkpoint `path` left keys of this version's stage-`stage` model
    `missing` or had `unexpected` ones."""
    def few(keys, kind):
        listed = ', '.join(keys[:3]) + (', ...' if len(keys) > 3 else '')
        return f'{kind} keys ({len(keys)})' + (f': {listed}' if keys else '')
    if missing or unexpected:
        raise SystemExit(f"{path} does not match this version's stage-{stage} model ({few(missing, 'missing')}; "
                         f"{few(unexpected, 'unexpected')}): use the checkpoints shipped with this version")


def load_checkpoint(path, device, heldout_ids=None):
    """A checkpoint written by training/train.py -> SAFE model in eval mode.  With `heldout_ids` (the images the model
    will be scored on), exits unless the checkpoint held out exactly those images (check_heldout)."""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if heldout_ids is not None:
        check_heldout(path, ck, heldout_ids)
    model = SAFE(ck['stage'])
    check_keys(path, ck['stage'], *model.load_state_dict(ck['state_dict'], strict=False))
    return model.to(device).eval()
