"""LPIPS metric wrapper (optional). Install `lpips` to use this file."""
import cv2
import lpips
import numpy as np
import torch

_lpips = None
_lpips_device = None


def _get_lpips(device: str = "cuda"):
    global _lpips, _lpips_device
    target = str(device)
    if _lpips is None or _lpips_device != target:
        _lpips = lpips.LPIPS(net="vgg").to(target).eval()
        _lpips_device = target
    return _lpips


def lpips_distance(img1, img2, device: str = "cuda") -> float:
    # Expect BGR uint8 in [0, 255]
    net = _get_lpips(device)
    rgb1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    t1 = torch.from_numpy(rgb1).permute(2, 0, 1).float() / 255.0
    t2 = torch.from_numpy(rgb2).permute(2, 0, 1).float() / 255.0
    t1 = (t1 * 2.0 - 1.0).unsqueeze(0).to(device)
    t2 = (t2 * 2.0 - 1.0).unsqueeze(0).to(device)

    with torch.no_grad():
        d = net(t1, t2).mean().item()
    return float(d)