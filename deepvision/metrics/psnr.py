"""Simple PSNR implementation for uint8 images."""
import numpy as np


def psnr(img1, img2, max_val: float = 255.0, eps: float = 1e-12) -> float:
    a = img1.astype(np.float32)
    b = img2.astype(np.float32)
    if max(float(a.max()), float(b.max())) <= 1.0 and max_val == 255.0:
        a *= 255.0
        b *= 255.0
    mse = float(np.mean((a - b) ** 2))
    if mse <= eps:
        return float("inf")
    return 20.0 * np.log10(max_val) - 10.0 * np.log10(mse)