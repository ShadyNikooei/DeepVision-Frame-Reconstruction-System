import torch
import cv2
import numpy as np

# Import project modules with precise addressing
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator
from deepvision.pipelines.interpolate import t_to_bgr_uint8, bgr_uint8_to_t

class AdaptiveInterpolator(torch.nn.Module):
    """
<<<<<<< HEAD
    Fully Autonomous Adaptive Interpolator:
    Intelligently switches between Classical Optical Flow and RIFE by dynamically 
    calculating the motion threshold per frame based on optical flow statistics.
    """
    def __init__(self, rife_impl=None, rife_ckpt=None):
        super().__init__()
        
        # 1. Load the Deep Learning Model (RIFE) for complex/rapid motions
        self.rife = RIFEInterpolator().load_pretrained(impl=rife_impl, ckpt_path=rife_ckpt)
        
        # 2. Load the Classical Model (Optical Flow) for low-motion scenes
        self.flow_classic = OpticalFlowInterpolator()
        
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
        
        # --- Step 2: Dynamic Autonomous Threshold Calculation ---
        # Compute threshold dynamically based on median and upper percentiles of the current frame pair's motion.
        median_motion = np.median(flow_mag)
        p95_motion = np.percentile(flow_mag, 95)
        
        # Dynamic threshold: adaptive baseline scaling from the scene's own motion distribution
        dynamic_threshold = median_motion + 0.3 * (p95_motion - median_motion)
        
        # Target metric for decision (95th percentile representing fast-moving objects)
        motion_metric = p95_motion
        
        # --- Step 3: Smart Autonomous Decision & Execution ---
        if motion_metric < dynamic_threshold:
            # Low motion relative to the scene context -> Use fast classical method
            return self.flow_classic(img0, img1, t)
        else:
            # High motion / complex movement -> Use RIFE neural network
=======
    Adaptive Interpolator:
    A hybrid class that intelligently switches between the classical method (Optical Flow)
    and the deep learning method (RIFE) based on the estimated motion magnitude within the scene.
    """
    def __init__(self, rife_impl=None, rife_ckpt=None, motion_threshold: float = 5.0):
        super().__init__()
        
        # 1. Load the Deep Learning Model (RIFE)
        # This model is utilized for complex scenes and rapid movements.
        self.rife = RIFEInterpolator().load_pretrained(impl=rife_impl, ckpt_path=rife_ckpt)
        
        # 2. Load the Classical Model (Optical Flow)
        # This model is used for low-motion and simple scenes (higher speed/efficiency).
        self.flow_classic = OpticalFlowInterpolator()
        
        # Decision Threshold (Switch to RIFE if motion exceeds this value)
        self.motion_threshold = motion_threshold
        
        # Set the processing device (CPU or GPU) based on RIFE model settings
        self.device = self.rife.device if self.rife.device else 'cpu'
        
        print(f"Adaptive switch threshold set to: {self.motion_threshold} (95th Percentile Flow Magnitude)")

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Main Decision Logic:
        First estimates the motion using robust percentiles, then executes the appropriate model.
        """
        # --- Step 1: Rapid Motion Estimation ---
        
        # Convert graphics tensors to NumPy format for OpenCV processing
        img0_bgr_np = t_to_bgr_uint8(img0)
        img1_bgr_np = t_to_bgr_uint8(img1)
        
        # Convert to Grayscale for faster optical flow calculation
        gray0 = cv2.cvtColor(img0_bgr_np, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(img1_bgr_np, cv2.COLOR_BGR2GRAY)
        
        # Use Gunnar Farneback algorithm to calculate the optical flow field
        flow = cv2.calcOpticalFlowFarneback(gray0, gray1, None, 0.5, 1, 15, 2, 5, 1.2, 0)
        
        # Calculate the magnitude of the motion vector for each pixel
        flow_mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        
        # Use the 95th percentile instead of mean to prevent static background 
        # from diluting the motion metric of fast-moving objects.
        motion_metric = np.percentile(flow_mag, 95)
        
        # --- Step 2: Decision and Execution ---
        
        if motion_metric < self.motion_threshold:
            # Case 1: Low Motion
            # Use the Classical Method -> Saves resources and time
            return self.flow_classic(img0, img1, t)
        else:
            # Case 2: High Motion
            # Use the RIFE Neural Network -> Higher accuracy for non-linear movements
>>>>>>> d40a531cba3a7b34245003330b161d6a508b2947
            return self.rife.interpolate(img0.to(self.device), img1.to(self.device), t=t.item())

    def interpolate(self, img0, img1, t=0.5):
        """
<<<<<<< HEAD
        Wrapper Method called by the inference pipeline.
=======
        Wrapper Method:
        This function is called by the 'infer_video.py' script.
        Its task is to convert the scalar time 't' into the appropriate tensor format and call forward().
>>>>>>> d40a531cba3a7b34245003330b161d6a508b2947
        """
        t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
        return self.forward(img0, img1, t_tensor)