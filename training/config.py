"""Training hyperparameters of SAFE on PolyU-v2."""
K_AUG, AUG_CACHE_SEED = 8, 200      # illuminant-rescale variants per training image, seed of their draw

MAX_EPOCHS, PATIENCE = 500, 40
BETAS = (0.9, 0.999)
ENTROPY_WEIGHT = 5e-4      # entropy of the pooling weights
AUX_WEIGHT = 0.5           # per-candidate auxiliary angular loss
SRM_CLIP = 1.0             # gradient-norm clip of the SRM-E parameters

STAGE = {
    1: dict(lr=0.0014652750881886873, weight_decay=0.00025360786530941563, grad_clip=0.4194589919515748,
            dropout=0.09109404681238745, lr_end_factor=0.3467609393828127, lcs_lr=0.0014652750881886873 * 0.20507684946724297,
            batch_size=64, aug_prob=0.5460773276837928, aug_seed_offset=8, workers=4, srm_lr=2e-2, srm_warmup=40),
    2: dict(lr=0.00019328021999727294, weight_decay=0.00040132410699013295, grad_clip=0.2198972538437131,
            dropout=0.12495110684128703, lr_end_factor=0.2705103440057425, lcs_lr=0.0006242506332931035 * 0.3680716825845926,
            batch_size=32, aug_prob=0.4221917524440112, aug_seed_offset=32, workers=2, srm_lr=0.002638142, srm_warmup=0,
            consistency_weight=0.16396957849275023, consistency_noise_std=0.08558094645593071),
}
