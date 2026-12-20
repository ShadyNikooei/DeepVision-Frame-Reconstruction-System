"""A pragmatic SSIM approximation using OpenCV; good enough for comparisons."""
import numpy as np
import cv2


def ssim(img1, img2) -> float:
    # Convert to luma (Y) plane
    y1 = cv2.cvtColor(img1, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    y2 = cv2.cvtColor(img2, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)

    # Guard in case float inputs in [0, 1] are ever passed
    if max(float(y1.max()), float(y2.max())) <= 1.0:
        y1 *= 255.0
        y2 *= 255.0

    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = np.maximum(cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2_sq, 0.0)
    sigma12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu12  # fixed: y1 * y2

    numerator = (2.0 * mu12 + C1) * (2.0 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(ssim_map))