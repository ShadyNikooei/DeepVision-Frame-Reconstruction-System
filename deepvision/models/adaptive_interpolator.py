import torch
import cv2
import numpy as np

# Import project modules with precise addressing
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator
from deepvision.pipelines.interpolate import t_to_bgr_uint8, bgr_uint8_to_t

class AdaptiveInterpolator(torch.nn.Module):
    """
    Fully Autonomous Adaptive Interpolator:
    Intelligently switches between Classical Optical Flow and RIFE by dynamically 
    calculating the motion threshold per frame based on optical flow statistics.
    """
    def __init__(self, rife_impl=None, rife_ckpt=None): # , motion_threshold: float = 5.0 (Legacy static parameter commented out)
        super().__init__()
        
        # 1. Load the Deep Learning Model (RIFE) for complex/rapid motions
        self.rife = RIFEInterpolator().load_pretrained(impl=rife_impl, ckpt_path=rife_ckpt)
        
        # 2. Load the Classical Model (Optical Flow) for low-motion scenes
        self.flow_classic = OpticalFlowInterpolator()
        
        # Legacy static threshold (kept commented out for reference)
        # self.motion_threshold = motion_threshold
        
        # Set processing device
        self.device = self.rife.device if self.rife.device else 'cpu'
        
        print("Autonomous Adaptive Interpolator initialized (Dynamic thresholding active).")

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Main Autonomous Logic:
        Computes flow magnitude, dynamically derives the switching threshold from scene statistics,
        and executes the optimal interpolator without manual tuning.
        """
        # --- Step 1: Rapid Motion Estimation ---
        img0_bgr_np = t_to_bgr_uint8(img0)
        img1_bgr_np = t_to_bgr_uint8(img1)
        
        gray0 = cv2.cvtColor(img0_bgr_np, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(img1_bgr_np, cv2.COLOR_BGR2GRAY)
        
        # Calculate optical flow field using Gunnar Farneback algorithm
        flow = cv2.calcOpticalFlowFarneback(gray0, gray1, None, 0.5, 1, 15, 2, 5, 1.2, 0)
        flow_mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)

        # --- Smooth flow magnitude to filter out outlier noise ---
        flow_mag = cv2.GaussianBlur(flow_mag, (5, 5), 0)
        
        # --- Step 2: Dynamic Autonomous Threshold Calculation ---
        median_motion = np.median(flow_mag)
        p95_motion = np.percentile(flow_mag, 95)
        
        # Dynamic threshold: adaptive baseline scaling from the scene's own motion distribution
        dynamic_threshold = median_motion + 0.15 * (p95_motion - median_motion)
        
        # Target metric for decision (95th percentile representing fast-moving objects)
        motion_metric = p95_motion
        
        # --- Legacy Static Threshold Implementation (Commented out) ---
        # if motion_metric < self.motion_threshold:
        #     return self.flow_classic(img0, img1, t)
        # else:
        #     return self.rife.interpolate(img0.to(self.device), img1.to(self.device), t=t.item())

        # --- Step 3: Smart Autonomous Decision & Execution ---
        if motion_metric < dynamic_threshold:
            # Low motion relative to the scene context -> Use fast classical method
            return self.flow_classic(img0, img1, t)
        else:
            # High motion / complex movement -> Use RIFE neural network
            return self.rife.interpolate(img0.to(self.device), img1.to(self.device), t=t.item())

    def interpolate(self, img0, img1, t=0.5):
        """
        Wrapper Method called by the inference pipeline.
        """
        t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
        return self.forward(img0, img1, t_tensor)