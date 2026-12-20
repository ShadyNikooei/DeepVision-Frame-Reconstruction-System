import argparse
import math
import os
from typing import Literal

import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

# Import project modules with precise addressing
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.pipelines.interpolate import bgr_uint8_to_t, t_to_bgr_uint8

MotionType = Literal["sudden", "normal"]


class AdaptiveInterpolator(torch.nn.Module):
    """
    Fully Autonomous Adaptive Interpolator:
    - Intelligently switches between Classical Optical Flow and RIFE using
      unit-consistent dispersion (std_motion vs. median_motion), a P99
      displacement threshold anchored to Farneback window size (no upper cap
      fallback to Optical Flow), and a low-median outlier guard.
    - Logs all switching decisions silently to a dedicated file.
    - Automatically identifies and stores 2 Sudden-Motion and 2 Normal-Motion samples
      along with all three model outputs (Classical CV, Pure RIFE, Proposed Hybrid)
      for PDF academic reporting.
    """

    def __init__(
        self,
        rife_impl=None,
        rife_ckpt=None,
        log_path: str = "results/switching_decisions.txt",
        win_size: int = 15,
        k: float = 1.5,
        alpha: float = 0.6,
        max_disp_cap: float = float("inf"),  # [FIXED] Default to inf so high-motion frames are not capped into Optical Flow
        min_median_floor: float = 0.5,
        low_median_guard: float = 0.1,
    ):
        super().__init__()

        if win_size <= 0:
            raise ValueError("win_size must be greater than 0.")
        if k < 0 or alpha < 0 or min_median_floor < 0 or low_median_guard < 0:
            raise ValueError(
                "k, alpha, min_median_floor, and low_median_guard must be non-negative."
            )
        # [FIXED] Allow math.inf while rejecting NaN and non-positive caps
        if math.isnan(max_disp_cap) or max_disp_cap <= 0:
            raise ValueError("max_disp_cap must be greater than 0 or inf.")

        # 1. Load the Deep Learning Model (RIFE) for complex/rapid/high-magnitude motions
        self.rife = RIFEInterpolator().load_pretrained(impl=rife_impl, ckpt_path=rife_ckpt)

        # 2. Load the Classical Model (Optical Flow) for low-motion scenes
        self.flow_classic = OpticalFlowInterpolator()

        # [FIXED] Normalize device to torch.device for safe tensor creation
        self.device = (
            torch.device(self.rife.device) if self.rife.device else torch.device("cpu")
        )

        # 3. Logging setup (Silent file logging)
        self.log_path = log_path
        log_dir = os.path.dirname(os.path.abspath(self.log_path))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(
                "Sample_ID | Motion_Category | Motion_Metric(P99) | Median_Motion | "
                "Std_Motion | High_Motion_Thresh | Active_Model_Chosen\n"
            )

        # 4. Switching thresholds & optional reference cap for diagnostics
        self.win_size = int(win_size)
        self.k = float(k)
        self.alpha = float(alpha)
        self.max_disp_cap = float(max_disp_cap)
        self.min_median_floor = float(min_median_floor)
        self.low_median_guard = float(low_median_guard)
        self.high_motion_thresh = self.alpha * float(self.win_size)
        self.exceeded_cap_count = 0  # [FIXED] Track frames exceeding an explicit finite cap

        # 5. Sample selection storage for paper qualitative benchmark
        self.selected_samples = {
            "sudden": [],  # Max 2 samples with sudden/abrupt or high-magnitude motion
            "normal": [],  # Max 2 samples with normal/smooth motion
        }
        self._sample_counter = 0

    def _compute_motion_stats(self, img0: torch.Tensor, img1: torch.Tensor):
        """Computes Farneback optical flow magnitude, dispersion, median, and P99."""
        img0_bgr_np = t_to_bgr_uint8(img0)
        img1_bgr_np = t_to_bgr_uint8(img1)

        gray0 = cv2.cvtColor(img0_bgr_np, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(img1_bgr_np, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            gray0, gray1, None, 0.5, 1, self.win_size, 2, 5, 1.2, 0
        )
        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        flow_mag = cv2.GaussianBlur(flow_mag, (5, 5), 0)

        # Filter out non-finite values before computing statistics
        arr = np.asarray(flow_mag, dtype=np.float32)
        clean_mag = arr[np.isfinite(arr)]

        if clean_mag.size == 0:
            return img0_bgr_np, img1_bgr_np, clean_mag, 0.0, 0.0, 0.0

        median_motion = float(np.median(clean_mag))
        std_motion = float(np.std(clean_mag))
        p99_motion = float(np.percentile(clean_mag, 99))

        return img0_bgr_np, img1_bgr_np, clean_mag, median_motion, std_motion, p99_motion

    def _classify_motion_type(
        self,
        clean_mag: np.ndarray,
        median_motion: float,
        std_motion: float,
        p99_motion: float,
    ) -> MotionType:
        """
        Classifies a frame pair as 'sudden' (RIFE) or 'normal' (Optical Flow):
        - Branch 1 (heterogeneous motion): median_motion >= min_median_floor and
          std_motion >= k * median_motion.
        - Branch 2 (high-magnitude motion): p99_motion >= high_motion_thresh (upper cap removed).
        - Guard (low-median outlier): when low_median_guard > 0 and median_motion < low_median_guard,
          route to RIFE if dispersion or P99 is elevated.
        """
        if clean_mag.size == 0 or not np.isfinite(median_motion):
            return "normal"

        # [FIXED] Diagnostic counter only; never drops extreme motion back to Optical Flow
        if math.isfinite(self.max_disp_cap) and np.isfinite(p99_motion) and p99_motion > self.max_disp_cap:
            self.exceeded_cap_count += 1

        # Branch 1: Heterogeneous / scattered motion relative to scene median
        is_high_scatter = (
            median_motion >= self.min_median_floor
            and std_motion >= (self.k * float(median_motion))
        )

        # [FIXED] Removed upper max_disp_cap bound to prevent inverse fallback to Optical Flow
        is_large_uniform_shift = (
            np.isfinite(p99_motion) and p99_motion >= self.high_motion_thresh
        )

        # Guard: Near-zero median with elevated scatter or P99 spikes
        is_low_median_outlier = (
            self.low_median_guard > 0.0
            and median_motion < self.low_median_guard
            and (
                std_motion >= (self.k * float(median_motion))
                or p99_motion >= self.high_motion_thresh
            )
        )

        if is_high_scatter or is_large_uniform_shift or is_low_median_outlier:
            return "sudden"
        return "normal"

    @staticmethod
    def _extract_t_float(t: torch.Tensor | float) -> float:
        if isinstance(t, torch.Tensor):
            val = float(t.detach().reshape(-1)[0].item())
        else:
            val = float(t)
        return val if np.isfinite(val) else 0.5

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        t: torch.Tensor,
        sample_id: str = None,
        gt_bgr: np.ndarray = None,
    ) -> torch.Tensor:
        """
        Main Autonomous Logic:
        1. Computes optical flow dispersion, median, and P99 statistics.
        2. Selects and executes RIFE ('sudden') or Optical Flow ('normal').
        3. Silently logs the switching decision to file.
        4. Stores up to 2 Sudden and 2 Normal samples with all 3 model outputs for PDF reporting.
        """
        if sample_id is None:
            sample_id = f"Sample_{self._sample_counter:04d}"
        self._sample_counter += 1

        (
            img0_bgr,
            img1_bgr,
            clean_mag,
            median_motion,
            std_motion,
            p99_motion,
        ) = self._compute_motion_stats(img0, img1)

        motion_category = self._classify_motion_type(
            clean_mag=clean_mag,
            median_motion=median_motion,
            std_motion=std_motion,
            p99_motion=p99_motion,
        )

        t_scalar = self._extract_t_float(t)  # [FIXED] Forward actual interpolation timestamp to RIFE
        img0_dev = img0.to(self.device)
        img1_dev = img1.to(self.device)

        # --- Smart Autonomous Decision & Execution ---
        if motion_category == "normal":
            chosen_model = "Optical_Flow_Classic"
            pred_adaptive = self.flow_classic(img0, img1, t)
        else:
            chosen_model = "RIFE_Neural_Network"
            pred_adaptive = self.rife.interpolate(img0_dev, img1_dev, t=t_scalar)

        # --- Silent File Logging ---
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{sample_id} | {motion_category.upper()} | {p99_motion:.4f} | "
                f"{median_motion:.4f} | {std_motion:.4f} | {self.high_motion_thresh:.4f} | "
                f"{chosen_model}\n"
            )

        # --- Capture Qualitative Benchmark Samples (2 Sudden + 2 Normal) ---
        if motion_category in ("sudden", "normal") and len(self.selected_samples[motion_category]) < 2:
            if chosen_model == "Optical_Flow_Classic":
                pred_classic = pred_adaptive
                pred_rife = self.rife.interpolate(img0_dev, img1_dev, t=t_scalar)
            else:
                pred_rife = pred_adaptive
                pred_classic = self.flow_classic(img0, img1, t)

            self.selected_samples[motion_category].append(
                {
                    "sample_id": sample_id,
                    "category": motion_category,
                    "p99_motion": p99_motion,
                    "std_motion": std_motion,
                    "high_motion_thresh": self.high_motion_thresh,
                    "chosen_model": chosen_model,
                    "input_i1_rgb": cv2.cvtColor(img0_bgr, cv2.COLOR_BGR2RGB),
                    "classic_cv_rgb": cv2.cvtColor(t_to_bgr_uint8(pred_classic), cv2.COLOR_BGR2RGB),
                    "raw_rife_rgb": cv2.cvtColor(t_to_bgr_uint8(pred_rife), cv2.COLOR_BGR2RGB),
                    "proposed_hybrid_rgb": cv2.cvtColor(t_to_bgr_uint8(pred_adaptive), cv2.COLOR_BGR2RGB),
                    "ground_truth_rgb": cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB) if gt_bgr is not None else None,
                }
            )

        return pred_adaptive

    def interpolate(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        t: float = 0.5,
        sample_id: str = None,
        gt_bgr: np.ndarray = None,
    ) -> torch.Tensor:
        """
        Standardized wrapper method called by the evaluation pipeline.
        Pass `sample_id` and `gt_bgr` (Ground Truth BGR frame) during benchmarking so selected
        samples include the benchmark frame in the final PDF comparison.
        """
        t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
        return self.forward(img0, img1, t_tensor, sample_id=sample_id, gt_bgr=gt_bgr)

    def export_comparison_pdf(
        self,
        pdf_path: str = "academic_exports/Qualitative_Motion_Benchmark_Report.pdf",
        png_dir: str = "academic_exports/selected_pngs",
    ):
        """
        Generates individual high-res PNG comparisons and compiles a multi-page academic PDF
        containing the 2 Sudden-Motion and 2 Normal-Motion benchmark grids.
        Columns: Input (I1) | Custom CV Baseline | Raw RIFE | Proposed Hybrid | Ground Truth (I2)
        """
        pdf_dir = os.path.dirname(os.path.abspath(pdf_path))
        if pdf_dir:  # [FIXED] Guard os.makedirs when pdf_path has no parent directory
            os.makedirs(pdf_dir, exist_ok=True)
        os.makedirs(png_dir, exist_ok=True)

        all_selected = self.selected_samples["sudden"] + self.selected_samples["normal"]
        if not all_selected:
            return

        with PdfPages(pdf_path) as pdf:
            for item in all_selected:
                has_gt = item["ground_truth_rgb"] is not None
                ncols = 5 if has_gt else 4
                fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4.5))

                axes[0].imshow(item["input_i1_rgb"])
                axes[0].set_title("Input (I1)", fontsize=11, fontweight="bold")

                axes[1].imshow(item["classic_cv_rgb"])
                axes[1].set_title("Custom CV Baseline", fontsize=11, fontweight="bold")

                axes[2].imshow(item["raw_rife_rgb"])
                axes[2].set_title("Raw RIFE", fontsize=11, fontweight="bold")

                axes[3].imshow(item["proposed_hybrid_rgb"])
                axes[3].set_title("Proposed Hybrid (Ours)", fontsize=11, fontweight="bold")

                if has_gt:
                    axes[4].imshow(item["ground_truth_rgb"])
                    axes[4].set_title("Ground Truth (I2)", fontsize=11, fontweight="bold")

                for ax in axes:
                    ax.axis("off")

                cat_label = (
                    "Sudden / Abrupt Motion"
                    if item["category"] == "sudden"
                    else "Normal / Smooth Motion"
                )
                fig.suptitle(
                    f"[{cat_label}] {item['sample_id']} | P99: {item['p99_motion']:.2f} | "
                    f"Std: {item['std_motion']:.2f} | Thresh: {item['high_motion_thresh']:.2f} | "
                    f"Switched To: {item['chosen_model']}",
                    fontsize=12,
                    y=1.02,
                )

                plt.tight_layout()
                png_file = os.path.join(
                    png_dir, f"{item['category']}_{item['sample_id']}_comparison.png"
                )
                plt.savefig(png_file, dpi=300, bbox_inches="tight")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def analyze_p99_log(log_path: str = "results/switching_decisions.txt") -> dict[str, float]:
    """Parses the switching log and prints P99 distribution percentiles."""
    p99_values = []
    with open(log_path, "r", encoding="utf-8") as f:
        next(f, None)  # skip header
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3:
                try:
                    val = float(parts[2])
                except ValueError:
                    continue
                if np.isfinite(val):
                    p99_values.append(val)

    if not p99_values:
        print(f"No valid P99 entries found in {log_path}.")
        return {}

    arr = np.array(p99_values, dtype=np.float32)
    percentiles = [50, 90, 95, 99, 99.5, 100]
    summary = {}
    for q in percentiles:
        value = float(np.percentile(arr, q))
        summary[f"P{q}"] = value
        print(f"P{q}: {value:.2f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze P99 motion log from AdaptiveInterpolator.")
    parser.add_argument(
        "--log-path",
        default="results/switching_decisions.txt",
        help="Path to switching_decisions.txt",
    )
    args = parser.parse_args()
    analyze_p99_log(args.log_path)