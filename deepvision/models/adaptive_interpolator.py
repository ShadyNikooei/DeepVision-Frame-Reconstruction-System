import os
<<<<<<< HEAD
from typing import Literal
=======
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Import project modules with precise addressing
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator
from deepvision.pipelines.interpolate import t_to_bgr_uint8, bgr_uint8_to_t

<<<<<<< HEAD
MotionType = Literal["sudden", "normal"]

=======
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0

class AdaptiveInterpolator(torch.nn.Module):
    """
    Fully Autonomous Adaptive Interpolator:
<<<<<<< HEAD
    - Intelligently switches between Classical Optical Flow and RIFE using
      unit-consistent dispersion (std_motion vs. median_motion) and a P99
      displacement band anchored to Farneback window size and a shared cap.
    - Logs all switching decisions silently to a dedicated file.
    - Automatically identifies and stores 2 Sudden-Motion and 2 Normal-Motion samples
      along with all three model outputs (Classical CV, Pure RIFE, Proposed Hybrid)
      for PDF academic reporting.
=======
    - Intelligently switches between Classical Optical Flow and RIFE using dynamic motion statistics.
    - Logs all switching decisions silently to a dedicated file.
    - Automatically identifies and stores 2 Sudden-Motion and 2 Normal-Motion samples along with
      all three model outputs (Classical CV, Pure RIFE, Proposed Hybrid) for PDF academic reporting.
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
    """

    def __init__(
        self,
        rife_impl=None,
        rife_ckpt=None,
        log_path: str = "results/switching_decisions.txt",
<<<<<<< HEAD
        win_size: int = 15,
        k: float = 1.5,
        alpha: float = 0.5,
        max_disp_cap: float = 120.0,
    ):
        super().__init__()

        if win_size <= 0:
            raise ValueError("win_size must be greater than 0.")
        if k < 0 or alpha < 0:
            raise ValueError("k and alpha must be non-negative.")
        if max_disp_cap <= 0:
            raise ValueError("max_disp_cap must be greater than 0.")

        # 1. Load the Deep Learning Model (RIFE) for complex/rapid/high-magnitude motions
=======
        sudden_motion_thresh: float = 4.5,
        normal_motion_range: tuple = (0.5, 2.5),
    ):
        super().__init__()

        # 1. Load the Deep Learning Model (RIFE) for complex/rapid motions
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
        self.rife = RIFEInterpolator().load_pretrained(impl=rife_impl, ckpt_path=rife_ckpt)

        # 2. Load the Classical Model (Optical Flow) for low-motion scenes
        self.flow_classic = OpticalFlowInterpolator()

        # Set processing device
        self.device = self.rife.device if self.rife.device else "cpu"

        # 3. Logging setup (Silent file logging)
        self.log_path = log_path
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(
<<<<<<< HEAD
                "Sample_ID | Motion_Category | Motion_Metric(P99) | Median_Motion | "
                "Std_Motion | High_Motion_Thresh | Active_Model_Chosen\n"
            )

        # 4. Switching thresholds & shared reference cap across all frames
        self.win_size = int(win_size)
        self.k = float(k)
        self.alpha = float(alpha)
        self.max_disp_cap = float(max_disp_cap)
        self.high_motion_thresh = self.alpha * float(self.win_size)

        # 5. Sample selection storage for paper qualitative benchmark
        self.selected_samples = {
            "sudden": [],  # Max 2 samples with sudden/abrupt or high-magnitude motion
=======
                "Sample_ID | Motion_Category | Motion_Metric(P95) | Median_Motion | "
                "Dynamic_Threshold | Active_Model_Chosen\n"
            )

        # 4. Sample selection criteria & storage for paper qualitative benchmark
        self.sudden_motion_thresh = sudden_motion_thresh
        self.normal_motion_range = normal_motion_range
        self.selected_samples = {
            "sudden": [],  # Max 2 samples with sudden/abrupt motion
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
            "normal": [],  # Max 2 samples with normal/smooth motion
        }
        self._sample_counter = 0

    def _compute_motion_stats(self, img0: torch.Tensor, img1: torch.Tensor):
<<<<<<< HEAD
        """Computes Farneback optical flow magnitude, dispersion, median, and P99."""
=======
        """Computes optical flow statistics and dynamic threshold."""
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
        img0_bgr_np = t_to_bgr_uint8(img0)
        img1_bgr_np = t_to_bgr_uint8(img1)

        gray0 = cv2.cvtColor(img0_bgr_np, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(img1_bgr_np, cv2.COLOR_BGR2GRAY)

<<<<<<< HEAD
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
        - Branch 1 (heterogeneous motion): std_motion >= k * median_motion (unit-consistent).
        - Branch 2 (uniform high-magnitude motion): high_motion_thresh <= p99_motion <= max_disp_cap,
          where high_motion_thresh = alpha * win_size and max_disp_cap is a shared reference cap.
        """
        if clean_mag.size == 0 or not np.isfinite(median_motion):
            return "normal"

        # Branch 1: Heterogeneous / scattered motion relative to scene median
        is_high_scatter = std_motion >= (self.k * float(median_motion))

        # Branch 2: High-magnitude uniform displacement within the shared reference cap
        is_large_uniform_shift = (
            self.high_motion_thresh <= p99_motion <= self.max_disp_cap
        )

        if is_high_scatter or is_large_uniform_shift:
            return "sudden"
        return "normal"
=======
        flow = cv2.calcOpticalFlowFarneback(gray0, gray1, None, 0.5, 1, 15, 2, 5, 1.2, 0)
        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        flow_mag = cv2.GaussianBlur(flow_mag, (5, 5), 0)

        median_motion = float(np.median(flow_mag))
        p95_motion = float(np.percentile(flow_mag, 95))
        dynamic_threshold = median_motion + 0.15 * (p95_motion - median_motion)

        return img0_bgr_np, img1_bgr_np, median_motion, p95_motion, dynamic_threshold

    def _classify_motion_type(self, median_motion: float, p95_motion: float) -> str:
        """
        Determines whether a frame pair represents 'sudden', 'normal', or 'static/other' motion.
        - Sudden motion: high P95 displacement combined with strong local jump relative to scene median.
        - Normal motion: moderate, continuous displacement within normal_motion_range.
        """
        if p95_motion >= self.sudden_motion_thresh and p95_motion > (median_motion * 2.2):
            return "sudden"
        elif self.normal_motion_range[0] <= p95_motion <= self.normal_motion_range[1]:
            return "normal"
        return "other"
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0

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
<<<<<<< HEAD
        1. Computes optical flow dispersion, median, and P99 statistics.
        2. Selects and executes RIFE ('sudden') or Optical Flow ('normal').
        3. Silently logs the switching decision to file.
        4. Stores up to 2 Sudden and 2 Normal samples with all 3 model outputs for PDF reporting.
=======
        1. Computes optical flow statistics and dynamic threshold.
        2. Selects and executes the optimal interpolator.
        3. Silently logs the switching decision to file.
        4. If sample qualifies as Sudden or Normal motion (up to 2 each), computes all 3 baselines
           (Classical CV, Pure RIFE, Adaptive Hybrid) and stores them for PDF report generation.
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
        """
        if sample_id is None:
            sample_id = f"Sample_{self._sample_counter:04d}"
        self._sample_counter += 1

<<<<<<< HEAD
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

        # --- Smart Autonomous Decision & Execution ---
        if motion_category == "normal":
=======
        img0_bgr, img1_bgr, median_motion, p95_motion, dynamic_threshold = self._compute_motion_stats(img0, img1)
        motion_metric = p95_motion
        motion_category = self._classify_motion_type(median_motion, p95_motion)


        # --- Smart Autonomous Decision & Execution ---
        use_classic = (motion_category == "normal") or ( motion_category == "other" and p95_motion < self.sudden_motion_thresh)

        if use_classic:
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
            chosen_model = "Optical_Flow_Classic"
            pred_adaptive = self.flow_classic(img0, img1, t)
        else:
            chosen_model = "RIFE_Neural_Network"
<<<<<<< HEAD
            pred_adaptive = self.rife.interpolate(
                img0.to(self.device), img1.to(self.device), t=0.5
            )

        # --- Silent File Logging ---
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{sample_id} | {motion_category.upper()} | {p99_motion:.4f} | "
                f"{median_motion:.4f} | {std_motion:.4f} | {self.high_motion_thresh:.4f} | "
                f"{chosen_model}\n"
=======
            pred_adaptive = self.rife.interpolate(img0.to(self.device), img1.to(self.device), t=0.5)
            
        # --- Silent File Logging ---
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{sample_id} | {motion_category.upper()} | {motion_metric:.4f} | "
                f"{median_motion:.4f} | {dynamic_threshold:.4f} | {chosen_model}\n"
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
            )

        # --- Capture Qualitative Benchmark Samples (2 Sudden + 2 Normal) ---
        if motion_category in ("sudden", "normal") and len(self.selected_samples[motion_category]) < 2:
            # Reuse already computed output and run the complementary model for fair 3-way comparison
            if chosen_model == "Optical_Flow_Classic":
                pred_classic = pred_adaptive
<<<<<<< HEAD
                pred_rife = self.rife.interpolate(
                    img0.to(self.device), img1.to(self.device), t=0.5
                )
=======
                pred_rife = self.rife.interpolate(img0.to(self.device), img1.to(self.device), t=0.5)
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
            else:
                pred_rife = pred_adaptive
                pred_classic = self.flow_classic(img0, img1, t)

            self.selected_samples[motion_category].append(
                {
                    "sample_id": sample_id,
                    "category": motion_category,
<<<<<<< HEAD
                    "p99_motion": p99_motion,
                    "std_motion": std_motion,
                    "high_motion_thresh": self.high_motion_thresh,
=======
                    "p95_motion": p95_motion,
                    "dynamic_threshold": dynamic_threshold,
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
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
        os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
        os.makedirs(png_dir, exist_ok=True)

        all_selected = self.selected_samples["sudden"] + self.selected_samples["normal"]
        if not all_selected:
            return

        with PdfPages(pdf_path) as pdf:
<<<<<<< HEAD
            for _, item in enumerate(all_selected):
=======
            for idx, item in enumerate(all_selected):
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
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

<<<<<<< HEAD
                cat_label = (
                    "Sudden / Abrupt Motion"
                    if item["category"] == "sudden"
                    else "Normal / Smooth Motion"
                )
                fig.suptitle(
                    f"[{cat_label}] {item['sample_id']} | P99: {item['p99_motion']:.2f} | "
                    f"Std: {item['std_motion']:.2f} | Thresh: {item['high_motion_thresh']:.2f} | "
                    f"Switched To: {item['chosen_model']}",
=======
                cat_label = "Sudden / Abrupt Motion" if item["category"] == "sudden" else "Normal / Smooth Motion"
                fig.suptitle(
                    f"[{cat_label}] {item['sample_id']} | Motion(P95): {item['p95_motion']:.2f} | "
                    f"Thresh: {item['dynamic_threshold']:.2f} | Switched To: {item['chosen_model']}",
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
                    fontsize=12,
                    y=1.02,
                )

                plt.tight_layout()
<<<<<<< HEAD
                png_file = os.path.join(
                    png_dir, f"{item['category']}_{item['sample_id']}_comparison.png"
                )
=======
                png_file = os.path.join(png_dir, f"{item['category']}_{item['sample_id']}_comparison.png")
>>>>>>> 1ea93ad02c8e01343117cb91de278fea338dceb0
                plt.savefig(png_file, dpi=300, bbox_inches="tight")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)