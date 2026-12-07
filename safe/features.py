"""SAFE features.

* `scene_descriptors`  static, fixed-axis descriptors of one image or tile (CPU; cached by prepare_data.py).
* `illum_features`     the 24-D illuminant features under a color axis w (batched, differentiable in w; any device).

Names: LCS = learned color space, the color axis w.  `modulation` = 4-D modulation features of an image or tile
(the color-blind subset of the scene descriptor in the paper), read by the confidence head; `scene_desc` = 8-D
scene descriptor of the full image (modulation features + color-aware extension), the LCS input; `specular` =
2-D specular log-chroma of an image or tile.

Summation order decides the last float bit: the operation order inside both is kept so that training
reproduces the released checkpoints bit for bit.  Do not "simplify" the arithmetic.
"""
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-9
VALID_THR = 1e-6           # a pixel is valid if R + G + B > VALID_THR
MIN_VALID = 10             # fewer valid pixels -> neutral output
TOP_K = 20                 # brightest / darkest pixels averaged
SAT_THR, DARK_THR = 0.98, 0.02
ENTROPY_BINS = 32
SPECULAR_INTENSITY_THR, SPECULAR_SATURATION_THR = 0.7, 0.2


# ---------------------------------------------------------------- static descriptors (CPU)
def scene_descriptors(chw):
    """(3,H,W) float32 linear RGB -> modulation (4,) = [entropy, PCA ratio, std_r, std_g], specular (2,) =
    [log R/G, log B/G] of the specular pixels, color-aware extension (4,) = [mean_r, mean_g, max_r, max_g]."""
    px = chw.permute(1, 2, 0).reshape(-1, 3)
    vp = px[px.sum(-1) > VALID_THR]
    if len(vp) < MIN_VALID:
        return np.array([0.5, 0.5, 0, 0], np.float32), np.zeros(2, np.float32), np.zeros(4, np.float32)
    s = vp.sum(-1, keepdim=True)
    chrom = (vp[:, :2] / s).numpy()

    hist = np.histogram2d(chrom[:, 0], chrom[:, 1], bins=ENTROPY_BINS, range=[[0, 1], [0, 1]])[0].flatten()
    hist = hist / (hist.sum() + EPS)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log(hist + EPS)) / np.log(ENTROPY_BINS * ENTROPY_BINS))

    c = chrom - chrom.mean(axis=0, keepdims=True)
    ev = np.linalg.eigvalsh(np.dot(c.T, c) / (len(c) - 1 + EPS))
    pca = float(ev[1] / (ev[1] + ev[0] + EPS))

    chrom_e = vp[:, :2] / (s + EPS)
    modulation = np.array([entropy, pca, chrom_e[:, 0].std(), chrom_e[:, 1].std()], np.float32)

    rgb_max, rgb_mean = vp.max(0).values, vp.mean(0)
    color_aware_desc = torch.cat([rgb_mean[:2] / (rgb_mean.sum() + EPS), rgb_max[:2] / (rgb_max.sum() + EPS)]).numpy()
    return modulation, _specular(vp).numpy(), color_aware_desc


def _log_ratio(channel, green):
    return torch.log(channel / (green + EPS) + EPS)


def _specular(vp):
    intensity = vp.sum(-1)
    pmax = vp.max(-1).values
    saturation = (pmax - vp.min(-1).values) / (pmax + EPS)
    mask = (intensity > SPECULAR_INTENSITY_THR * intensity.max()) & (saturation < SPECULAR_SATURATION_THR)
    if int(mask.sum()) < 5:      # fallback 1: the least saturated 30% of the brightest 5%
        top = torch.topk(intensity, max(5, int(0.05 * len(intensity)))).indices
        mask = torch.zeros(len(intensity), dtype=torch.bool)
        mask[top] = saturation[top] <= torch.quantile(saturation[top], 0.3)
        if int(mask.sum()) < 3:  # fallback 2: mean RGB
            m = vp.mean(0)
            return torch.stack([_log_ratio(m[0], m[1]), _log_ratio(m[2], m[1])])
    sp = vp[mask]
    return torch.stack([_log_ratio(sp[:, 0], sp[:, 1]).mean(), _log_ratio(sp[:, 2], sp[:, 1]).mean()])


def to_chw(hwc):
    return torch.from_numpy(np.ascontiguousarray(hwc)).permute(2, 0, 1).contiguous()


def tile_descriptors(chw, scales):
    """(3,H,W) -> modulation (T,4), specular (T,2) of every tile, scale-major, row-major."""
    modulation, specular = [], []
    for n in scales:
        h, w = chw.shape[1] // n, chw.shape[2] // n
        for i in range(n):
            for j in range(n):
                tile = chw[:, i * h:(i + 1) * h, j * w:(j + 1) * w].contiguous()
                tile_modulation, tile_specular, _ = scene_descriptors(tile)
                modulation.append(tile_modulation)
                specular.append(tile_specular)
    return np.stack(modulation), np.stack(specular)


def candidate_descriptors(hwc, scales):
    """(H,W,3) float32 -> modulation (1+T,4), specular (1+T,2) of the full image (row 0) and its tiles,
    scene_desc (8,) = full-image modulation + color-aware extension (the LCS input)."""
    chw = to_chw(hwc)
    full_modulation, full_specular, color_aware_desc = scene_descriptors(chw)
    modulation, specular = tile_descriptors(chw, scales)
    return (np.concatenate([full_modulation[None], modulation]), np.concatenate([full_specular[None], specular]),
            np.concatenate([full_modulation, color_aware_desc]))


# ---------------------------------------------------------------- 24-D illuminant features
CHUNK_ELEMS = 6_000_000    # peak-memory guard: (samples x pixels) handled at once


def sobel_magnitude(x):
    b, c, h, w = x.shape
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                      device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    flat = x.reshape(b * c, 1, h, w)
    gx, gy = F.conv2d(flat, sx, padding=1), F.conv2d(flat, sy, padding=1)
    return torch.sqrt(gx * gx + gy * gy + EPS).view(b, c, h, w)


def _chrom(rgb, w):
    weighted = rgb * w
    return weighted[..., :2] / weighted.sum(-1, keepdim=True).clamp_min(EPS)


def _topk_chrom(pixels, brightness, mask, largest, w, fallback):
    """Chromaticity of the mean of the TOP_K brightest (darkest) pixels of `mask`; `fallback` if it is empty."""
    b, p, _ = pixels.shape
    k = min(TOP_K, p)
    fill = torch.tensor(float('-inf') if largest else float('inf'), device=pixels.device, dtype=pixels.dtype)
    idx = torch.topk(torch.where(mask, brightness, fill), k, dim=1, largest=largest).indices
    sel = torch.gather(pixels, 1, idx.unsqueeze(-1).expand(b, k, 3))
    slot = torch.gather(mask, 1, idx).to(pixels.dtype)
    n = slot.sum(1)
    rgb = (sel * slot.unsqueeze(-1)).sum(1) / n.clamp_min(1.0).unsqueeze(-1)
    return torch.where((n > 0).unsqueeze(-1), _chrom(rgb, w), fallback)


def _stats(pixels, psum_view, psum, w):
    """(B,P,3) -> chromaticity of [max, mean, bright, dark] (B,8), chromaticity std (B,2), valid (B,P), ok (B,)."""
    dtype = pixels.dtype
    zero = torch.zeros((), device=pixels.device, dtype=dtype)
    neg_inf = torch.tensor(float('-inf'), device=pixels.device, dtype=dtype)
    valid = psum_view > VALID_THR
    cnt = valid.sum(1)
    ok = cnt >= MIN_VALID
    vf = valid.to(dtype)
    cntf = cnt.to(dtype).clamp_min(1.0)

    max_rgb = torch.where(ok.unsqueeze(-1), torch.where(valid.unsqueeze(-1), pixels, neg_inf).amax(1), zero)
    mean_rgb = (pixels * vf.unsqueeze(-1)).sum(1) / cntf.unsqueeze(-1)
    max_chrom, mean_chrom = _chrom(max_rgb, w), _chrom(mean_rgb, w)

    bmax = torch.where(ok, torch.where(valid, psum, neg_inf).amax(1), zero).unsqueeze(-1)
    bright = _topk_chrom(pixels, psum, valid & (psum < SAT_THR * bmax), True, w, mean_chrom)
    dark = _topk_chrom(pixels, psum, valid & (psum > DARK_THR * bmax), False, w, mean_chrom)
    stats8 = torch.where(ok.unsqueeze(-1), torch.cat([max_chrom, mean_chrom, bright, dark], -1), zero)

    weighted = pixels * w.unsqueeze(1)
    L = torch.where(valid, weighted.sum(-1), torch.tensor(EPS, device=pixels.device, dtype=dtype)).clamp_min(EPS)
    chrom = weighted[..., :2] / L.unsqueeze(-1) * vf.unsqueeze(-1)
    dev = (chrom - (chrom.sum(1) / cntf.unsqueeze(-1)).unsqueeze(1)) * vf.unsqueeze(-1)
    var = (dev * dev).sum(1) / (cntf - 1.0).clamp_min(1.0).unsqueeze(-1)      # unbiased, as torch.std
    return stats8, torch.where(ok.unsqueeze(-1), var.clamp_min(0.0).sqrt(), zero), valid, ok


def _dichromatic_direction(pixels, w, psum, valid, ok):
    """First principal direction of the brightness^2-weighted chromaticity distribution, (B,2)."""
    b = pixels.size(0)
    dtype = pixels.dtype
    zero = torch.zeros((), device=pixels.device, dtype=dtype)
    vf = valid.to(dtype)
    weighted = pixels * w.unsqueeze(1)
    chrom = weighted[..., :2] / weighted.sum(-1).clamp_min(EPS).unsqueeze(-1) * vf.unsqueeze(-1)
    weights = psum * psum * vf
    weights = weights / weights.sum(1, keepdim=True).clamp_min(EPS)
    mean = (chrom * weights.unsqueeze(-1)).sum(1)
    wt = (chrom - mean.unsqueeze(1)) * vf.unsqueeze(-1) * weights.clamp_min(0.0).sqrt().unsqueeze(-1)
    cx, cy = wt[..., 0], wt[..., 1]                   # explicit sums: a batched matmul rounds differently
    cxx, cxy, cyy = (cx * cx).sum(1), (cx * cy).sum(1), (cy * cy).sum(1)
    cov = torch.stack([torch.stack([cxx, cxy], -1), torch.stack([cxy, cyy], -1)], -2)

    ev = torch.linalg.eigvalsh(torch.nan_to_num(cov))
    lmax = ev[:, -1].abs()
    ambiguous = ((ev[:, -1] - ev[:, 0]).abs() <= 1e-3 * lmax.clamp_min(1e-30)) | (lmax <= 1e-12)
    degenerate = ambiguous & ok
    finite = torch.isfinite(cov).all(-1).all(-1)
    eye = torch.eye(2, device=pixels.device, dtype=dtype).expand(b, 2, 2)
    direction = torch.linalg.eigh(torch.where(finite.view(b, 1, 1), cov, eye))[1][:, :, -1]
    failed = ~finite

    if bool(ambiguous.any()):     # covariance is round-off: recompute per sample, without gradient
        fb = torch.zeros_like(direction)
        with torch.no_grad():
            for i in torch.nonzero(degenerate).flatten().tolist():
                vp = pixels[i][valid[i]]
                s = vp.sum(-1)
                wtd = vp * w[i].unsqueeze(0)
                ch = wtd[:, :2] / wtd.sum(-1).clamp_min(EPS).unsqueeze(-1)
                wg = s * s
                wg = wg / wg.sum().clamp_min(EPS)
                cen = (ch - (ch * wg.unsqueeze(-1)).sum(0)) * wg.unsqueeze(-1).clamp_min(0.0).sqrt()
                try:
                    fb[i] = torch.linalg.eigh(cen.t() @ cen)[1][:, -1]
                except Exception:      # broad on purpose: how eigh reports non-convergence depends on the backend
                    fb[i] = torch.tensor([1.0, 0.0], device=fb.device, dtype=dtype)
        direction = torch.where(degenerate.unsqueeze(-1), fb, torch.nan_to_num(direction))
        failed = failed & ~degenerate

    direction = torch.where(direction[:, :1] < 0, -direction, direction)      # sign convention
    unit_x = torch.zeros_like(direction)
    unit_x[:, 0] = 1.0
    direction = torch.where(failed.unsqueeze(-1), unit_x, direction)
    return torch.where(ok.unsqueeze(-1), direction, zero)


def illum_features(images, specular, w):
    """images (B,3,H,W), specular (B,2), color axis w (B,3) -> (B,24):
    [0:8] image chromaticity statistics, [8:16] edge chromaticity statistics, [16:18] specular,
    [18:20] image chromaticity std, [20:22] edge chromaticity std, [22:24] dichromatic direction."""
    b, _, h, wd = images.shape
    p = h * wd
    edges = sobel_magnitude(images)
    out = torch.empty(b, 24, device=images.device, dtype=images.dtype)
    step = max(1, min(b, CHUNK_ELEMS // max(p, 1)))
    for s in range(0, b, step):
        e = min(b, s + step)
        # two brightness sums per map (channel-last view / contiguous copy): they differ by 1 ulp on CUDA
        # and each drives a different mask (kept for bit-exactness)
        pix_v = images[s:e].permute(0, 2, 3, 1).reshape(e - s, p, 3)
        edg_v = edges[s:e].permute(0, 2, 3, 1).reshape(e - s, p, 3)
        pix_vs, edg_vs = pix_v.sum(-1), edg_v.sum(-1)
        pix, edg = pix_v.contiguous(), edg_v.contiguous()
        pix_s, edg_s = pix.sum(-1), edg.sum(-1)
        wc = w[s:e]               # one slice: its consumers' gradients are summed in creation order
        image_stats, image_std, valid, ok = _stats(pix, pix_vs, pix_s, wc)
        edge_stats, edge_std, _, _ = _stats(edg, edg_vs, edg_s, wc)
        out[s:e] = torch.cat([image_stats, edge_stats, specular[s:e], image_std, edge_std,
                              _dichromatic_direction(pix, wc, pix_s, valid, ok)], -1)
    return out
