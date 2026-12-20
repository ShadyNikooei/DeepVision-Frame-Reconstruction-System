import cv2
import numpy as np

def analyze_motion(frame_a: np.ndarray, frame_c: np.ndarray):
    """
    Converts RGB frames to grayscale, computes dense optical flow (Farneback),
    and calculates robust motion statistics using percentiles to determine 
    the significance of movement without noise distortion.
    """
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_RGB2GRAY)
    gray_c = cv2.cvtColor(frame_c, cv2.COLOR_RGB2GRAY)

    # Compute dense optical flow (Farneback) with optimized parameters
    flow = cv2.calcOpticalFlowFarneback(
        gray_a, gray_c,
        None,
        pyr_scale=0.5,
        levels=5,
        winsize=25,
        iterations=5,
        poly_n=3,
        poly_sigma=1.2,
        flags=0
    )

    # Calculate the magnitude of displacement vectors
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # Robust statistical motion threshold using 85th percentile to handle noise gracefully
    threshold = np.percentile(mag, 85)

    # Calculate the percentage of pixels exhibiting motion greater than the threshold
    high_motion_ratio = (np.sum(mag > threshold) / mag.size) * 100.0

    return gray_a, flow, threshold, high_motion_ratio


def hybrid_optical_flow_interpolation(frame_a: np.ndarray, frame_c: np.ndarray, fix_border: bool = True) -> np.ndarray:
    """
    Interpolates an intermediate frame between two input frames using optimized 
    classical optical flow (Farneback), CUBIC remapping, robust border handling, 
    and post-processing median denoising for high-speed benchmark evaluation.
    """
    gray_a, flow, _, high_motion_ratio = analyze_motion(frame_a, frame_c)

    # If motion between frames is extremely low, apply fast and clean linear blending
    if high_motion_ratio < 0.5:
        blended = 0.5 * frame_a.astype(np.float32) + 0.5 * frame_c.astype(np.float32)
        return np.clip(blended, 0, 255).astype(np.uint8)

    h, w = gray_a.shape
    X, Y = np.meshgrid(np.arange(w), np.arange(h))

    # Scale displacement vectors for half-time step mapping
    half_vx = flow[..., 0] * 0.5
    half_vy = flow[..., 1] * 0.5

    warped_a = np.zeros_like(frame_a, dtype=np.float32)
    warped_c = np.zeros_like(frame_c, dtype=np.float32)

    # Coordinate maps for forward and backward warping
    map_ax = (X + half_vx).astype(np.float32)
    map_ay = (Y + half_vy).astype(np.float32)
    map_cx = (X - half_vx).astype(np.float32)
    map_cy = (Y - half_vy).astype(np.float32)

    # Process each RGB color channel independently
    for k in range(3):
        channel_a = frame_a[:, :, k].astype(np.float32)
        channel_c = frame_c[:, :, k].astype(np.float32)

        # Fast and clean warping via cv2.remap using CUBIC interpolation and REFLECT border mode
        warped_a[:, :, k] = cv2.remap(
            channel_a, map_ax, map_ay, 
            interpolation=cv2.INTER_CUBIC, 
            borderMode=cv2.BORDER_REFLECT
        )
        warped_c[:, :, k] = cv2.remap(
            channel_c, map_cx, map_cy, 
            interpolation=cv2.INTER_CUBIC, 
            borderMode=cv2.BORDER_REFLECT
        )

    # Blend the forward and backward warped frames equally
    blended = 0.5 * warped_a + 0.5 * warped_c

    # Post-processing median blur to remove high-frequency optical flow artifacts
    blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
    blended_denoised = cv2.medianBlur(blended_uint8, 3)

    return blended_denoised