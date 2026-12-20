# DeepVision — Frame Reconstruction & Interpolation (Classical + RIFE + Adaptive)

DeepVision is a **video frame reconstruction and temporal interpolation pipeline** that unifies **three interchangeable interpolation paths** into a single modular architecture:

- **Classical Computer Vision Path (`OpticalFlowInterpolator`)**  
  HSV-based keyframe detection + Farnebäck dense optical-flow estimation + hybrid `cv2.remap` / boundary-corrected warping.
- **Deep-Learning Path (`RIFEInterpolator` — RIFE v4.25)**  
  High-fidelity neural video frame interpolation using RIFE v4.25 (`Practical_RIFE`) as the high-accuracy benchmark.
- **Adaptive Switching Path (`AdaptiveInterpolator` — Proposed Hybrid)**  
  Autonomous runtime model router that evaluates inter-frame Farnebäck optical-flow statistics ($P_{99}$ displacement, scene median motion $\text{median}(M)$, and dispersion $\text{std}(M)$) with an uncapped high-motion threshold ($\alpha \cdot \text{win\_size}$, default `max_disp_cap = inf`) and a `low_median_guard` to dispatch smooth/low-motion frames to Classical Optical Flow and abrupt/high-motion frames to RIFE v4.25.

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

The three-way benchmark was executed on the **Vimeo-90K Triplet Test Split (1,891 triplets)** using identical inputs and paired per-sample telemetry (`ResourceMonitor` via NVML/`nvidia-smi` + `psutil`, with `exceeded_max_disp_cap = 0` under `max_disp_cap = inf`, `alpha = 0.6`, and `low_median_guard = 0.1`):

| Method | Samples | PSNR ($\uparrow$) | SSIM ($\uparrow$) | LPIPS ($\downarrow$) | RIFE Usage | Avg Latency | FPS | Total Time | CPU Avg / Max | Peak RAM | GPU Avg / Max | GPU Mem Avg | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure Optical Flow** | 1,891 | 22.9147 dB | 0.6835 | 0.2766 | 0.00% | 62.013 ms | 16.13 | 117.27 s | 73.00% / 100.0% | 2611.46 MB | 31.04% / 60.0% | 14.86% | 461.80 MB |
| **Pure RIFE** | 1,891 | 25.5106 dB | 0.7603 | 0.2021 | 100.00% | 26.161 ms | 38.22 | 49.47 s | 70.42% / 100.0% | 2611.44 MB | 53.86% / 64.0% | 27.84% | 466.34 MB |
| **Adaptive Hybrid (Ours)** | 1,891 | 24.7513 dB | 0.7350 | 0.2264 | 69.38% | 71.487 ms | 13.99 | 135.18 s | 71.76% / 100.0% | 2611.43 MB | 31.19% / 55.0% | 17.03% | 464.0 MB |

### Paired Accuracy Delta & Speedup (Hybrid vs. Baselines)

- **PSNR drops vs. Pure RIFE (all):** 982 / 1,891 samples
- **Delta PSNR on Flow-routed frames vs. Pure RIFE:** `-2.4799 dB`
- **PSNR gains vs. Pure Optical Flow (all):** 1,303 / 1,891 samples
- **Delta PSNR on RIFE-routed frames vs. Pure Optical Flow:** `+2.6470 dB`
- **Speedup vs. Pure RIFE:** `0.37x` (CPU Farnebäck & per-frame routing overhead currently dominate end-to-end latency on Colab)
- **Speedup vs. Pure Optical Flow:** `0.87x`

> **Note on Metrics & Telemetry:**
> - **PSNR / SSIM / LPIPS:** Higher PSNR/SSIM and lower LPIPS indicate closer reconstruction and perceptual fidelity to the ground-truth middle frame ($I_{gt}$).
> - **GPU / CPU Monitoring:** Recorded across each evaluation mode's loop (`ResourceMonitor`), including metric evaluation in the outer window; `VRAM_Peak_MB` reflects `torch.cuda.max_memory_allocated()`.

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

- **Dataset Name:** **Vimeo-90K Triplet Dataset** (Test Split)
- **Total Evaluated Samples:** **1,891 frame triplets** (`Sample_0000` through `Sample_1890`)
- **Triplet Structure:** Each sample consists of three consecutive frames $(I_0, I_{gt}, I_1)$ where $I_0$ and $I_1$ are passed as boundary inputs at $t = 0.5$, and the synthesized frame $\hat{I}_{0.5}$ is benchmarked against the ground-truth middle frame $I_{gt}$.
- **Automated Backup:** Upon completion of the three-way evaluation loop (`hybrid`, `pure_rife`, `pure_flow`), logs, per-mode CSVs, `comparison_summary.csv`, `three_way_comparison_report.txt`, and PDF/PNG exports are synced to Google Drive (`/content/drive/MyDrive/MyProject_Data/Vimeo90K_Adaptive_Results`).

## Adaptive Switching Criteria & Mathematical Formulation

To avoid the inverse-fallback bug where frames exceeding an upper displacement cap were dropped back to `Optical_Flow_Classic`, the router removes the upper cap from Branch 2 (`max_disp_cap = inf` by default) and pairs Farnebäck dispersion with a low-median outlier guard:

### 1. Motion Feature Extraction (`_compute_motion_stats`)

1. Convert boundary tensors $I_0, I_1$ to grayscale frames $G_0, G_1$.
2. Compute dense optical flow vectors $(u, v)$ using **Farnebäck Optical Flow** (`cv2.calcOpticalFlowFarneback`, pyramid scale `0.5`, window size `win_size = 15`).
3. Compute flow magnitude $M = \sqrt{u^2 + v^2}$ and apply a $5 \times 5$ Gaussian smoothing filter.
4. Extract finite-value statistics per frame pair:
   - **Median Motion:** $M_{\text{median}} = \text{median}(M)$
   - **Dispersion:** $\sigma_M = \text{std}(M)$
   - **99th Percentile Motion:** $M_{P99} = \text{Percentile}_{99}(M)$
   - **High-Motion Threshold:** $\tau_{\text{high}} = \alpha \cdot \text{win\_size}$ (default $\alpha = 0.6 \implies 9.0$)

### 2. Motion Regime Classification (`_classify_motion_type`)

- **Branch 1 (High Scatter):** $M_{\text{median}} \ge \tau_{\text{floor}}$ and $\sigma_M \ge k \cdot M_{\text{median}}$ (defaults: $\tau_{\text{floor}} = 0.5$, $k = 1.5$)
- **Branch 2 (Large / High-Magnitude Shift — Uncapped):** $M_{P99} \ge \tau_{\text{high}}$
- **Low-Median Guard:** If $\tau_{\text{guard}} > 0$ (default `0.1`) and $M_{\text{median}} < \tau_{\text{guard}}$ with $\sigma_M \ge k \cdot M_{\text{median}}$ or $M_{P99} \ge \tau_{\text{high}}$, route to `sudden`
- **Diagnostic Counter:** `exceeded_cap_count` tracks frames above a finite `max_disp_cap` without altering routing.

### 3. Model Routing Decision (`forward`)

- **Route to `RIFE_Neural_Network` (`sudden`):** Triggered whenever any of the three conditions above holds.
- **Route to `Optical_Flow_Classic` (`normal`):** Triggered otherwise (or when flow magnitude data is empty/non-finite).

## System Architecture & Class Interactions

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
|  1. _compute_motion_stats()  -> Farnebäck Flow -> (Median, Std, P99)       |
|  2. _classify_motion_type()  -> Labels: SUDDEN | NORMAL (uncapped P99)   |
|  3. Autonomous Router        -> Selects Classical CV or RIFE v4.25          |
|  4. Silent Logger            -> Appends decision to switching_decisions.txt |
|  5. Benchmark Sampler        -> Captures 2 Sudden + 2 Normal 5-col grids    |
+------------------------+---------------------------------+------------------+
                         |                                 |
         Normal / Low    |                                 | Sudden / High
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
|          Tensor Utilities, ResourceMonitor & Quantitative Metrics           |
|  - deepvision/pipelines/interpolate.py (t_to_bgr_uint8, bgr_uint8_to_t)     |
|  - ResourceMonitor (NVML/nvidia-smi GPU + psutil CPU/RAM telemetry)         |
|  - deepvision/metrics/ (psnr.py, ssim.py, lpips_net.py)                     |
+-----------------------------------------------------------------------------+
```

### Key Class Responsibilities

- **`AdaptiveInterpolator` (`deepvision/models/adaptive_interpolator.py`):** Subclasses `torch.nn.Module`. Coordinates motion analysis, executes the selected backend, logs every decision silently, and invokes `export_comparison_pdf()` to render 300 DPI PNGs and a multi-page PDF.
- **`RIFEInterpolator` (`deepvision/models/rife_wrapper.py`):** Dynamically imports the RIFE v4.25 architecture (`Practical_RIFE.RIFE4_25.RIFE4_25.model:Model`), loads pretrained checkpoints, and handles tensor device placement.
- **`OpticalFlowInterpolator` (`deepvision/models/optical_flow_wrapper.py`):** Provides a standardized PyTorch-compatible interface around the original B.Sc. classical optical-flow interpolation routine.
- **`deepvision/pipelines/interpolate.py`:** Provides bidirectional conversion helpers (`t_to_bgr_uint8`, `bgr_uint8_to_t`) between normalized PyTorch tensors $(B, C, H, W)$ and OpenCV BGR NumPy arrays.

## Logging, Artifacts & Output Files

| Artifact Path | Format | Description |
| :--- | :--- | :--- |
| `results/switching_decisions.txt` | Pipe-delimited `.txt` | Silent per-sample routing log (`Sample_ID`, `Motion_Category`, `P99`, `Median_Motion`, `Std_Motion`, `High_Motion_Thresh`, `Active_Model_Chosen`). |
| `results/metrics_hybrid.csv` | `.csv` | Per-sample Hybrid metrics (`psnr`, `ssim`, `lpips`, `elapsed_ms`, `chosen_model`). |
| `results/metrics_pure_rife.csv` | `.csv` | Per-sample Pure RIFE baseline metrics. |
| `results/metrics_pure_flow.csv` | `.csv` | Per-sample Pure Optical Flow baseline metrics. |
| `results/comparison_summary.csv` | `.csv` | Three-way summary table including accuracy, FPS, CPU/RAM, and GPU/VRAM telemetry. |
| `results/three_way_comparison_report.txt` | `.txt` | Combined accuracy, speed, hardware telemetry, and paired delta report. |
| `academic_exports/Qualitative_Motion_Benchmark_Report.pdf` | `.pdf` | Multi-page visual comparison report (2 Sudden + 2 Normal samples). |
| `academic_exports/selected_pngs/*.png` | `.png` (300 DPI) | Individual 5-column comparison grids. |

## Hardware Acceleration (GPU / CUDA) & Device Fallback

- **GPU Execution (Recommended):** When CUDA is available (`torch.cuda.is_available() == True`), `RIFEInterpolator` runs on GPU while `OpticalFlowInterpolator` executes on CPU via OpenCV/NumPy.
- **Device-Safe Patching & CPU Fallback:** Hardcoded `.cuda()` calls inside `Practical_RIFE` are patched to resolve `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.

## Core Libraries & Dependencies

| Library | Role in Pipeline |
| :--- | :--- |
| **`torch` & `torchvision`** | Tensor operations, `nn.Module` architecture, GPU/CUDA acceleration, and VGG19 perceptual backbone. |
| **`opencv-python` (`cv2`)** | Farnebäck dense optical flow, Gaussian filtering, color-space conversions, and `cv2.remap` warping. |
| **`numpy` & `pandas`** | Motion statistics ($P_{99}$, median, std), array operations, and CSV aggregation. |
| **`psutil`** | System CPU utilization and process RSS RAM monitoring. |
| **`matplotlib` (`PdfPages`)** | Rendering 300 DPI 5-column comparison grids and PDF reports. |
| **`lpips` & `scikit-image`** | Perceptual LPIPS and structural similarity evaluation. |
| **`scipy`** | `RegularGridInterpolator` for classical boundary/edge hole-filling. |
| **`datasets` & `pyarrow`** | Loading Vimeo-90K Parquet test splits. |
| **`tqdm`** | Real-time evaluation progress bars. |

## Folder Structure

```text
DeepVision-Frame-Reconstruction-System/
├── academic_exports/
│   ├── Qualitative_Motion_Benchmark_Report.pdf
│   └── selected_pngs/
│       ├── sudden_Sample_0000_comparison.png
│       ├── sudden_Sample_0001_comparison.png
│       ├── normal_Sample_0345_comparison.png
│       └── normal_Sample_0386_comparison.png
├── computer_vision_/
│   ├── hybrid_optical_flow_interpolation.py
│   ├── keyframe_extraction.py
│   ├── main.py
│   └── make_incomplete_video.py
├── deepvision/
│   ├── metrics/
│   ├── models/
│   ├── pipelines/
│   └── scripts/
├── Practical_RIFE/
├── results/
│   ├── switching_decisions.txt
│   ├── metrics_hybrid.csv
│   ├── metrics_pure_rife.csv
│   ├── metrics_pure_flow.csv
│   ├── comparison_summary.csv
│   └── three_way_comparison_report.txt
└── output/ | vid_out/ | temp/
```

## Setup & Installation

### Option A — GPU (Google Colab / Linux / Windows with NVIDIA CUDA)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install lpips scikit-image datasets pyarrow tqdm matplotlib pandas psutil opencv-python numpy scipy
```

### Option B — CPU Fallback

```bash
pip install torch torchvision torchaudio
pip install lpips scikit-image datasets pyarrow tqdm matplotlib pandas psutil opencv-python numpy scipy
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

```bash
python deepvision/scripts/infer_video.py \
    --input incomplete_video.mp4 \
    --output adaptive_out.mp4 \
    --adaptive \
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

1. **Keyframe Extraction:** Computes inter-frame HSV differences, smooths them, and selects salient keyframes.
2. **Incomplete Video Generation:** Drops frames to emulate packet loss or low-FPS capture.
3. **Hybrid Classical Interpolation:** Estimates Farnebäck flow, warps with `cv2.remap`, and repairs boundaries via `scipy.interpolate.RegularGridInterpolator`.

## Troubleshooting

- **`AssertionError: Torch not compiled with CUDA enabled`:** Enable a GPU runtime or verify `Practical_RIFE` uses `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.
- **Broken Image Links in GitHub README:** Ensure `academic_exports/selected_pngs/*.png` are committed to the branch.
- **High Hybrid Latency:** Farnebäck flow and per-frame Python/OpenCV conversions run on CPU; scoping `ResourceMonitor` strictly around the interpolation block isolates model telemetry from metric calculation.

## Git Hygiene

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