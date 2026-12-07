import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
import lpips
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

# Import project modules
from deepvision.models.adaptive_interpolator import AdaptiveInterpolator
from deepvision.pipelines.interpolate import t_to_bgr_uint8, bgr_uint8_to_t
from deepvision.utils.seed import set_seed


def evaluate_vimeo90k_benchmark(
    rife_impl: str = "Practical_RIFE.RIFE4_25.RIFE4_25.model:Model",
    rife_ckpt: str = "Practical_RIFE/RIFE4_25/RIFE4_25/train_log/flownet.pkl",
    seed: int = 42
):
    # 1. Set random seed for reproducibility
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # 2. Initialize Autonomous Adaptive Hybrid Interpolator
    print("[INFO] Initializing Adaptive Hybrid Interpolator...")
    interpolator = AdaptiveInterpolator(
        rife_impl=rife_impl,
        rife_ckpt=rife_ckpt,
        log_path="results/switching_decisions.txt"
    ).to(device)

    # 3. Setup LPIPS metric model
    print("[INFO] Loading LPIPS metric model...")
    loss_fn_lpips = lpips.LPIPS(net='alex').to(device)

    # 4. Load Vimeo-90K Triplet Test Dataset
    print("[INFO] Loading Vimeo-90K dataset (test split)...")
    dataset = load_dataset("vimeo90k", "triplet", split="test")

    # 5. Setup Metrics Logging File
    metrics_log_path = "results/vimeo90k_metrics_log.txt"
    os.makedirs("results", exist_ok=True)
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        f.write("Sample_ID | PSNR | SSIM | LPIPS\n")

    print(f"[INFO] Starting evaluation benchmark on {len(dataset)} samples...")

    psnr_list, ssim_list, lpips_list = [], [], []

    # 6. Evaluation Loop over Vimeo-90K Dataset
    for idx, sample in enumerate(tqdm(dataset, desc="Benchmarking Vimeo-90K")):
        sample_id = f"Sample_{idx:04d}"

        # Vimeo-90K triplet structure: [Frame 0 (I1), Frame 1 (Ground Truth Middle), Frame 2 (I2)]
        frames = sample['images']
        img0_np = np.array(frames[0]) # Start frame
        gt_np = np.array(frames[1])   # Ground truth target frame
        img1_np = np.array(frames[2]) # End frame

        # Convert RGB numpy arrays to model input tensors (1, 3, H, W) normalized in [0, 1]
        img0_t = bgr_uint8_to_t(cv2.cvtColor(img0_np, cv2.COLOR_RGB2BGR)).unsqueeze(0).to(device)
        img1_t = bgr_uint8_to_t(cv2.cvtColor(img1_np, cv2.COLOR_RGB2BGR)).unsqueeze(0).to(device)
        gt_bgr = cv2.cvtColor(gt_np, cv2.COLOR_RGB2BGR)

        # Run Autonomous Hybrid Interpolation (t=0.5 for middle frame)
        # Passing sample_id and gt_bgr allows automatic collection for the PDF report
        pred_tensor = interpolator.interpolate(
            img0=img0_t, 
            img1=img1_t, 
            t=0.5, 
            sample_id=sample_id, 
            gt_bgr=gt_bgr
        )

        # Convert predicted tensor back to BGR uint8 numpy array
        pred_bgr = t_to_bgr_uint8(pred_tensor)

        # Compute quantitative image quality metrics
        psnr_val = compute_psnr(gt_bgr, pred_bgr, data_range=255)
        ssim_val = compute_ssim(gt_bgr, pred_bgr, channel_axis=2, data_range=255)

        # Compute LPIPS (requires tensors normalized to [-1, 1])
        pred_lpips = torch.from_numpy(cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
        gt_lpips = torch.from_numpy(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
        with torch.no_grad():
            lpips_val = loss_fn_lpips(pred_lpips.to(device), gt_lpips.to(device)).item()

        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
        lpips_list.append(lpips_val)

        # Log sample metrics
        with open(metrics_log_path, "a", encoding="utf-8") as f:
            f.write(f"{sample_id} | {psnr_val:.4f} | {ssim_val:.4f} | {lpips_val:.4f}\n")

    # 7. Print Final Benchmark Summary
    print("\n" + "="*40)
    print("      VIMEO-90K BENCHMARK RESULTS")
    print("="*40)
    print(f"Average PSNR  : {np.mean(psnr_list):.2f} dB")
    print(f"Average SSIM  : {np.mean(ssim_list):.4f}")
    print(f"Average LPIPS : {np.mean(lpips_list):.4f}")
    print("="*40)

    # 8. Export Academic Qualitative Comparison PDF Report
    print("[INFO] Generating qualitative comparison PDF report (Sudden & Normal samples)...")
    interpolator.export_comparison_pdf()
    print("[SUCCESS] Benchmark and report generation completed successfully!")


if __name__ == "__main__":
    evaluate_vimeo90k_benchmark()