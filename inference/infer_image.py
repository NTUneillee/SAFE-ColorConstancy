"""Estimate the illuminant of one linear-RGB image (8/16-bit file).

    python -m inference.infer_image --ckpt checkpoints/s200/stage2_fold0.pt image.png
"""
import argparse

import torch

from safe.config import SCALES
from safe.data import load_image
from safe.features import candidate_descriptors, to_chw
from safe.model import load_checkpoint


@torch.no_grad()
def estimate_illuminant(model, image, device):
    """(SIZE,SIZE,3) float32 linear RGB in [0,1], as load_image returns -> unit-norm illuminant RGB (3,)."""
    modulation, specular, scene_desc = (torch.from_numpy(x).unsqueeze(0).to(device)
                                              for x in candidate_descriptors(image, SCALES))
    px = to_chw(image).unsqueeze(0).to(device)
    pred = model(px, scene_desc, modulation, specular)['pred'][0]
    return (pred / pred.norm()).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image', help='8/16-bit linear RGB image file')
    ap.add_argument('--ckpt', required=True, help='checkpoint written by training/train.py')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    r, g, b = estimate_illuminant(load_checkpoint(args.ckpt, device), load_image(args.image), device)
    print(f'illuminant (unit RGB): {r:.6f} {g:.6f} {b:.6f}')
    print(f'white-balance gains (G = 1): {g / r:.4f} 1.0000 {g / b:.4f}')


if __name__ == '__main__':
    main()
