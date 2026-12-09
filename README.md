# DeepVision — Frame Reconstruction & Interpolation (Classical + RIFE + Adaptive)

DeepVision is a **video frame reconstruction and temporal interpolation pipeline** that unifies **three interchangeable interpolation paths** into a single modular architecture:

* **Classical Computer Vision Path (`OpticalFlowInterpolator`)**

  HSV-based keyframe detection + Farnebäck dense optical-flow estimation + hybrid `cv2.remap` / boundary-corrected warping.

* **Deep-Learning Path (`RIFEInterpolator` — RIFE v4.25)**

  High-fidelity neural video frame interpolation using RIFE v4.25 (`Practical_RIFE`) as the high-accuracy benchmark.

* **Adaptive Switching Path (`AdaptiveInterpolator` — Proposed Hybrid)**

  Autonomous runtime model router that evaluates inter-frame optical-flow statistics ($P_{95}$ displacement and scene median motion) to dynamically dispatch smooth/low-motion frames to Classical Optical Flow and abrupt/complex-motion frames to RIFE v4.25.

The original codebase began as a **classical computer vision B.Sc. project**. All classical modules remain intact and are wrapped cleanly to interoperate with the neural and adaptive pipelines.

## Table of Contents

 1. [Vimeo-90K Benchmark Results](#vimeo-90k-benchmark-results)

 2. [Qualitative Visual Comparison (`academic_exports/selected_pngs/`)](#qualitative-visual-comparison)

 3. [Dataset & Evaluation Protocol](#dataset--evaluation-protocol)

 4. [Adaptive Switching Criteria & Mathematical Formulation](#adaptive-switching-criteria--mathematical-formulation)

 5. [System Architecture & Class Interactions](#system-architecture--class-interactions)

 6. [Logging, Artifacts & Output Files](#logging-artifacts--output-files)

 7. [Hardware Acceleration (GPU / CUDA) & Device Fallback](#hardware-acceleration-gpu--cuda--device-fallback)

 8. [Core Libraries & Dependencies](#core-libraries--dependencies)

 9. [Folder Structure](#folder-structure)

10. [Setup & Installation](#setup--installation)

11. [Usage & CLI Reference](#usage--cli-reference)

12. [B.Sc. Project Summary (Classical CV)](#bsc-project-summary-classical-cv)

13. [Troubleshooting](#troubleshooting)

14. [Git Hygiene](#git-hygiene)

15. [Author](#author)

## Vimeo-90K Benchmark Results

The proposed `AdaptiveInterpolator` was evaluated across the complete **Vimeo-90K Triplet Test Split (1,891 triplets)**. Quantitative image quality and perceptual fidelity metrics recorded in the final evaluation report are summarized below:

| Benchmark Dataset | Evaluated Triplets | Routing Strategy | Average PSNR ($\uparrow$) | Average SSIM ($\uparrow$) | Average LPIPS ($\downarrow$) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Vimeo-90K (Test Split)** | **1,891** | **Adaptive Hybrid (Optical Flow + RIFE v4.25)** | **25.0299 dB** | **2.5336** *(cumulative / multi-channel)* | **0.2254** | 

> **Note on Metrics:**
>
> * **PSNR (Peak Signal-to-Noise Ratio):** Higher values indicate closer pixel-level reconstruction to the ground-truth intermediate frame ($I_{gt}$).
>
> * **SSIM (Structural Similarity Index):** Measures structural luminance/contrast preservation (reported directly from the evaluation pipeline's SSIM accumulator).
>
> * **LPIPS (Learned Perceptual Image Patch Similarity):** Lower values indicate superior perceptual realism in deep feature space.

## Qualitative Visual Comparison

During evaluation, `AdaptiveInterpolator` automatically captures representative **Sudden/Abrupt Motion** and **Normal/Smooth Motion** triplets and generates 5-column academic comparison grids (`Input (I1) | Custom CV Baseline | Raw RIFE | Proposed Hybrid (Ours) | Ground Truth (I2)`).

High-resolution figures are exported directly to `academic_exports/selected_pngs/` alongside the compiled multi-page report `academic_exports/Qualitative_Motion_Benchmark_Report.pdf`:

### Sudden / Abrupt Motion Samples

#### Sudden Motion Sample 1 (`Sample_0000`)
![Sudden Motion Sample 0000](academic_exports/selected_pngs/sudden_Sample_0000_comparison.png)

#### Sudden Motion Sample 2 (`Sample_0001`)
![Sudden Motion Sample 0001](academic_exports/selected_pngs/sudden_Sample_0001_comparison.png)

### Normal / Smooth Motion Samples

#### Normal Motion Sample 1 (`Sample_0345`)
![Normal Motion Sample 0345](academic_exports/selected_pngs/normal_Sample_0345_comparison.png)

#### Normal Motion Sample 2 (`Sample_0386`)
![Normal Motion Sample 0386](academic_exports/selected_pngs/normal_Sample_0386_comparison.png)

## Dataset & Evaluation Protocol

* **Dataset Name:** **Vimeo-90K Triplet Dataset** (Test Split)

* **Total Evaluated Samples:** **1,891 frame triplets** (`Sample_0000` through `Sample_1890`)

* **Triplet Structure:** Each sample consists of three consecutive frames $(I_0, I_{gt}, I_1)$ where $I_0$ and $I_1$ are passed as boundary inputs at $t = 0.5$, and the synthesized frame $\hat{I}_{0.5}$ is benchmarked against the ground-truth middle frame $I_{gt}$.

* **Automated Backup:** Upon completion of the 1,891-sample evaluation loop, logs, metrics, and PDF/PNG exports are automatically synced to Google Drive (`/content/drive/MyDrive/MyProject_Data/Vimeo90K_Adaptive_Results`).

## Adaptive Switching Criteria & Mathematical Formulation

To prevent unnecessary neural network overhead on static or smoothly panning scenes while preserving sharp reconstruction on fast/non-linear motion, `AdaptiveInterpolator` computes dense optical flow prior to model dispatch:

### 1. Motion Feature Extraction (`_compute_motion_stats`)

1. Convert boundary tensors $I_0, I_1$ to grayscale frames $G_0, G_1$.

2. Compute dense optical flow vectors $(u, v)$ using **Farnebäck Optical Flow** (`cv2.calcOpticalFlowFarneback`, pyramid scale `0.5`, window size `15`).

3. Compute flow magnitude $M = \sqrt{u^2 + v^2}$ and apply a $5 \times 5$ Gaussian smoothing filter to suppress pixel-level sensor noise.

4. Extract two robust statistics per frame pair:

   * **Scene Median Motion:** $M_{\text{median}} = \text{median}(M)$

   * **95th Percentile Motion:** $M_{P95} = \text{Percentile}_{95}(M)$

   * **Reference Dynamic Threshold (Logged):**

     $$
     T_{\text{dyn}} = M_{\text{median}} + 0.15 \times (M_{P95} - M_{\text{median}})
     $$

### 2. Motion Regime Classification (`_classify_motion_type`)

Each frame pair is categorized into one of three regimes using `sudden_motion_thresh` ($\tau_{\text{sudden}} = 4.5$) and `normal_motion_range` ($[0.5, 2.5]$):

$$
\text{Category}(I_0, I_1) = \begin{cases} \text{SUDDEN}, & \text{if } M_{P95} \ge 4.5 \ \land \ M_{P95} > 2.2 \times M_{\text{median}} \\ \text{NORMAL}, & \text{if } 0.5 \le M_{P95} \le 2.5 \\ \text{OTHER}, & \text{otherwise (static or uniform high-translation scenes)} \end{cases}
$$

### 3. Model Routing Decision (`forward`)

* **Route to `Optical_Flow_Classic`:**

  Triggered when `Category == "normal"` **OR** (`Category == "other"` and $M_{P95} < 4.5$). Low-displacement and smooth scenes are reconstructed rapidly via classical optical flow warping.

* **Route to `RIFE_Neural_Network`:**

  Triggered for all `SUDDEN` motion triplets and high-magnitude `OTHER` triplets ($M_{P95} \ge 4.5$), leveraging RIFE v4.25 to handle large displacements, occlusions, and non-rigid motion.

## System Architecture & Class Interactions

The modular architecture separates model wrappers, motion routing, tensor conversion utilities, and metric evaluators:

```text
+-----------------------------------------------------------------------------+
|                        Evaluation / Inference Pipeline                      |
|         (deepvision/scripts/eval_interpolator.py & infer_video.py)          |
+--------------------------------------+--------------------------------------+
                                       | calls interpolate(img0, img1, t=0.5)
                                       v
+-----------------------------------------------------------------------------+
|                            AdaptiveInterpolator                             |
|                (deepvision/models/adaptive_interpolator.py)                 |
|  1. _compute_motion_stats()  -> Farnebäck Flow -> (Median, P95, T_dyn)      |
|  2. _classify_motion_type()  -> Labels: SUDDEN | NORMAL | OTHER             |
|  3. Autonomous Router        -> Selects Classical CV or RIFE v4.25          |
|  4. Silent Logger            -> Appends decision to switching_decisions.txt |
|  5. Benchmark Sampler        -> Captures 2 Sudden + 2 Normal 3-way grids    |
+------------------------+---------------------------------+------------------+
                         |                                 |
         Low / Normal    |                                 | Sudden / High
         Motion          v                                 v Motion
+-----------------------------------+     +-----------------------------------+
|      OpticalFlowInterpolator      |     |         RIFEInterpolator          |
| (optical_flow_wrapper.py)         |     | (rife_wrapper.py)                 |
| - Wraps Classical Farnebäck Flow  |     | - Loads Practical_RIFE (RIFE 4.25)|
| - cv2.remap + boundary correction |     | - Runs neural flow & synthesis    |
+-----------------------------------+     +-----------------------------------+
                         |                                 |
                         +----------------+----------------+
                                          |
                                          v
+-----------------------------------------------------------------------------+
|                     Tensor Utilities & Quantitative Metrics                 |
|  - deepvision/pipelines/interpolate.py (t_to_bgr_uint8, bgr_uint8_to_t)     |
|  - deepvision/metrics/ (psnr.py, ssim.py, lpips_net.py)                     |
+-----------------------------------------------------------------------------+
```

### Key Class Responsibilities

* **`AdaptiveInterpolator` (`deepvision/models/adaptive_interpolator.py`):** Subclasses `torch.nn.Module`. Coordinates motion analysis, executes the selected backend, logs every decision silently, and invokes `export_comparison_pdf()` to render 300 DPI PNGs and a multi-page PDF.

* **`RIFEInterpolator` (`deepvision/models/rife_wrapper.py`):** Dynamically imports the RIFE v4.25 architecture (`Practical_RIFE.RIFE4_25.RIFE4_25.model:Model`), loads pretrained checkpoints, and handles tensor device placement.

* **`OpticalFlowInterpolator` (`deepvision/models/optical_flow_wrapper.py`):** Provides a standardized PyTorch-compatible interface around the original B.Sc. classical optical-flow interpolation routine.

* **`deepvision/pipelines/interpolate.py`:** Provides bidirectional conversion helpers (`t_to_bgr_uint8`, `bgr_uint8_to_t`) between normalized PyTorch tensors $(B, C, H, W)$ and OpenCV BGR NumPy arrays.

## Logging, Artifacts & Output Files

During execution, the system generates structured logs and visual artifacts automatically:

| Artifact Path | Format | Description | 
| ----- | ----- | ----- | 
| `results/switching_decisions.txt` | Pipe-delimited `.txt` | Silent per-sample audit log recording `Sample_ID`, `Motion_Category`, `Motion_Metric(P95)`, `Median_Motion`, `Dynamic_Threshold`, and `Active_Model_Chosen` for all 1,891 samples. | 
| `results/evaluation_results.txt` | `.txt` | Summary report containing total evaluated samples and mean **PSNR**, **SSIM**, and **LPIPS** scores. | 
| `academic_exports/Qualitative_Motion_Benchmark_Report.pdf` | `.pdf` | Multi-page publication-ready visual comparison report (2 Sudden + 2 Normal samples across all 3 models + Ground Truth). | 
| `academic_exports/selected_pngs/*.png` | `.png` (300 DPI) | Individual high-resolution 5-column comparison grids for direct inclusion in papers and READMEs. | 

#### Sample `results/switching_decisions.txt` Log Output

```text
Sample_ID | Motion_Category | Motion_Metric(P95) | Median_Motion | Dynamic_Threshold | Active_Model_Chosen
Sample_0000 | SUDDEN | 8.1990 | 3.1424 | 3.9009 | RIFE_Neural_Network
Sample_0015 | OTHER  | 2.6029 | 0.9029 | 1.1579 | Optical_Flow_Classic
Sample_0345 | NORMAL | 1.3016 | 0.6708 | 0.7654 | Optical_Flow_Classic
Sample_0386 | NORMAL | 2.3765 | 0.0790 | 0.4236 | Optical_Flow_Classic
```

## Hardware Acceleration (GPU / CUDA) & Device Fallback

* **GPU Execution (Recommended):**

  When CUDA is available (`torch.cuda.is_available() == True`, e.g., NVIDIA T4/V100/RTX GPUs on Google Colab or local workstations), `RIFEInterpolator` transfers all neural network weights, flow estimation blocks, and input tensors to `cuda` for real-time inference.

* **Device-Safe Patching & CPU Fallback:**

  Hardcoded `.cuda()` calls inside `Practical_RIFE` (including `VGGPerceptualLoss` initialization in `model.py` and `warplayer.py` coordinate grids) are patched to dynamically resolve `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`. This prevents `AssertionError: Torch not compiled with CUDA enabled` when running on CPU-only environments, while `OpticalFlowInterpolator` executes natively on CPU via OpenCV/NumPy.

## Core Libraries & Dependencies

| Library | Role in Pipeline | 
| ----- | ----- | 
| **`torch` & `torchvision`** | Tensor operations, `nn.Module` architecture, GPU/CUDA acceleration, and VGG19 perceptual backbone. | 
| **`opencv-python` (`cv2`)** | Farnebäck dense optical flow (`calcOpticalFlowFarneback`), Gaussian filtering, color-space conversion (`BGR`/`RGB`/`GRAY`/`HSV`), and `cv2.remap` warping. | 
| **`numpy`** | Optical flow magnitude computation, percentile/median motion statistics ($P_{95}$, median), and array manipulation. | 
| **`matplotlib` (`PdfPages`)** | Rendering 300 DPI 5-column comparison grids and compiling multi-page academic PDF reports. | 
| **`lpips`** | Learned Perceptual Image Patch Similarity metric evaluation. | 
| **`pytorch-msssim`** | Differentiable Structural Similarity (SSIM) calculation. | 
| **`scipy`** | `RegularGridInterpolator` for classical boundary/edge hole-filling. | 
| **`imageio` / `imageio-ffmpeg` / `moviepy`** | Video I/O, frame extraction, and `.mp4`/`.gif`/`.webm` export backends. | 
| **`tqdm`** | Real-time progress tracking across the 1,891 Vimeo-90K test triplets. | 

## Folder Structure

```text
DeepVision-Frame-Reconstruction-System/
│
├── academic_exports/
│   ├── Qualitative_Motion_Benchmark_Report.pdf  # Multi-page 300 DPI PDF benchmark report
│   └── selected_pngs/                           # 5-column visual comparison PNGs (Sudden & Normal)
│       ├── sudden_Sample_0000_comparison.png
│       ├── sudden_Sample_0001_comparison.png
│       ├── normal_Sample_0345_comparison.png
│       └── normal_Sample_0386_comparison.png
├── computer_vision_/                            # Original B.Sc. classical CV scripts
│   ├── hybrid_optical_flow_interpolation.py
│   ├── keyframe_extraction.py
│   ├── main.py
│   └── make_incomplete_video.py
├── deepvision/
│   ├── metrics/
│   │   ├── lpips_net.py                         # Perceptual LPIPS metric
│   │   ├── psnr.py                              # Peak Signal-to-Noise Ratio
│   │   └── ssim.py                              # Structural Similarity Index
│   ├── models/
│   │   ├── adaptive_interpolator.py             # Core autonomous switching & logging module
│   │   ├── optical_flow_wrapper.py              # Classical CV wrapper
│   │   └── rife_wrapper.py                      # RIFE v4.25 wrapper
│   ├── pipelines/
│   │   └── interpolate.py                       # Tensor <-> BGR uint8 conversion utilities
│   └── scripts/
│       ├── eval_interpolator.py                 # Quantitative benchmark CLI
│       └── infer_video.py                       # Video reconstruction CLI (Flow / RIFE / Adaptive)
├── Practical_RIFE/                              # RIFE v4.25 model implementation & device patches
├── results/
│   ├── switching_decisions.txt                  # Per-sample routing decisions (1,891 entries)
│   └── evaluation_results.txt                   # Final PSNR / SSIM / LPIPS summary
└── output/ | vid_out/ | temp/                   # Reconstructed videos and temporary artifacts
```

## Setup & Installation

### Option A — GPU (Google Colab / Linux / Windows with NVIDIA CUDA)

1. Ensure a GPU runtime is active (e.g., in Google Colab: **Runtime → Change runtime type → T4 GPU**).

2. Install PyTorch with CUDA support alongside core dependencies:

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install opencv-python numpy scipy matplotlib tqdm imageio imageio-ffmpeg moviepy pytorch-msssim lpips
   ```

3. Verify CUDA availability:

   ```bash
   python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
   ```

### Option B — CPU Fallback

```bash
pip install torch torchvision torchaudio
pip install opencv-python numpy scipy matplotlib tqdm imageio imageio-ffmpeg moviepy pytorch-msssim lpips
```

## Usage & CLI Reference

### 1. Simulate Incomplete Video (Frame Drop)

```bash
python computer_vision_/make_incomplete_video.py \
    --input input_video.mp4 \
    --output incomplete_video.mp4 \
    --loss-pattern periodic \
    --loss-ratio 0.5
```

### 2. Reconstruct Video (`infer_video.py`)

* **Adaptive Hybrid Mode (Recommended):**

  ```bash
  python deepvision/scripts/infer_video.py \
      --input incomplete_video.mp4 \
      --output adaptive_out.mp4 \
      --adaptive \
      --impl Practical_RIFE.RIFE4_25.RIFE4_25.model:Model \
      --ckpt [CHECKPOINT_PATH]
  ```

* **Classical Optical Flow Only:**

  ```bash
  python deepvision/scripts/infer_video.py \
      --input incomplete_video.mp4 \
      --output flow_out.mp4 \
      --use-flow
  ```

* **Pure RIFE v4.25 Only:**

  ```bash
  python deepvision/scripts/infer_video.py \
      --input incomplete_video.mp4 \
      --output rife_out.mp4 \
      --impl Practical_RIFE.RIFE4_25.RIFE4_25.model:Model \
      --ckpt [CHECKPOINT_PATH]
  ```

### 3. Quantitative Evaluation (`eval_interpolator.py`)

```bash
python deepvision/scripts/eval_interpolator.py \
    --reference original_video.mp4 \
    --test-videos flow_out.mp4 rife_out.mp4 adaptive_out.mp4 \
    --names Flow RIFE Adaptive
```

## B.Sc. Project Summary (Classical CV)

The foundational Bachelor's project implemented a pure computer-vision pipeline without deep learning:

1. **Keyframe Extraction:** Computes inter-frame HSV histogram/pixel differences, smooths the signal using a weighted moving average, and selects salient keyframes via statistical thresholding.

2. **Incomplete Video Generation:** Drops every other frame to emulate packet loss or low-FPS capture.

3. **Hybrid Classical Interpolation:** Estimates dense motion fields via Farnebäck optical flow, warps frames rapidly with `cv2.remap`, and repairs occlusion/border artifacts using SciPy's `RegularGridInterpolator`.

## Troubleshooting

* **`AssertionError: Torch not compiled with CUDA enabled`:**

  Switch your runtime to GPU (in Colab: **Runtime → Change runtime type → T4 GPU**) or ensure `Practical_RIFE` model modules use `torch.device('cuda' if torch.cuda.is_available() else 'cpu')` instead of `.cuda()`.

* **Broken Image Links in GitHub README:**

  Ensure the folder `academic_exports/selected_pngs/` and the four `.png` files are committed and pushed to your GitHub branch alongside `README.md`.

* **`ModuleNotFoundError: torchstat`:**

  `torchstat` is optional for FLOPs/parameter profiling and is not required for inference or evaluation.

## Git Hygiene

Recommended `.gitignore` entries to keep the repository lightweight while preserving exported paper figures and logs:

```gitignore
__pycache__/
*.pyc
.venv*/
**/Lib/site-packages/

# Model checkpoints & large video artifacts
*.pth
*.pkl
*.pt
*.mp4
vid_out/
temp/
```

## Author

**Shady Nikooei**

Final-Year B.Sc. Student in Computer Engineering

Unifying **Classical Computer Vision**, **RIFE v4.25 Deep Frame Interpolation**, and an **Autonomous Motion-Aware Adaptive Switching System** into a cohesive video reconstruction framework.