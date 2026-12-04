#import torch
#import torch.nn as nn

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#backwarp_tenGrid = {}


#def warp(tenInput, tenFlow):
#    k = (str(tenFlow.device), str(tenFlow.size()))
#    if k not in backwarp_tenGrid:
#        tenHorizontal = torch.linspace(-1.0, 1.0, tenFlow.shape[3], device=device).view(
#            1, 1, 1, tenFlow.shape[3]).expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
#        tenVertical = torch.linspace(-1.0, 1.0, tenFlow.shape[2], device=device).view(
#            1, 1, tenFlow.shape[2], 1).expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
 #       backwarp_tenGrid[k] = torch.cat(
 #           [tenHorizontal, tenVertical], 1).to(device)
#
 #   tenFlow = torch.cat([tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
  #                       tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0)], 1)

   # g = (backwarp_tenGrid[k] + tenFlow).permute(0, 2, 3, 1)
    #return torch.nn.functional.grid_sample(input=tenInput, grid=g, mode='bilinear', padding_mode='border', align_corners=True)


import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backwarp_tenGrid = {}

def get_base_grid(tenFlow):
    """Generates and caches a normalized coordinate grid [-1, 1] matching the flow tensor."""
    k = (str(tenFlow.device), str(tenFlow.size()))
    if k not in backwarp_tenGrid:
        B, _, H, W = tenFlow.shape
        tenHorizontal = torch.linspace(-1.0, 1.0, W, device=tenFlow.device).view(
            1, 1, 1, W).expand(B, -1, H, -1)
        tenVertical = torch.linspace(-1.0, 1.0, H, device=tenFlow.device).view(
            1, 1, H, 1).expand(B, -1, -1, W)
        backwarp_tenGrid[k] = torch.cat([tenHorizontal, tenVertical], 1)
    return backwarp_tenGrid[k]

def warp(tenInput, tenFlow, tenFlowBack=None, occlusion_threshold=1.5, return_mask=False):
    """
    Occlusion-aware Backward Warping with Forward-Backward Consistency Check.
    
    Args:
        tenInput (Tensor): Source image tensor of shape (B, C, H, W).
        tenFlow (Tensor): Forward optical flow from target to source (B, 2, H, W).
        tenFlowBack (Tensor, optional): Backward optical flow from source to target (B, 2, H, W).
                                        If provided, enables strict occlusion/ghosting removal.
        occlusion_threshold (float): Pixel error threshold for forward-backward consistency check.
        return_mask (bool): If True, returns (warped_image, validity_mask).
        
    Returns:
        Tensor (or tuple): Warped image tensor, and optionally the soft validity mask (1=valid, 0=occluded).
    """
    B, C, H, W = tenInput.shape
    base_grid = get_base_grid(tenFlow)

    # 1. Normalize pixel-level flow to [-1, 1] coordinate space
    norm_flow = torch.cat([
        tenFlow[:, 0:1, :, :] / ((W - 1.0) / 2.0),
        tenFlow[:, 1:2, :, :] / ((H - 1.0) / 2.0)
    ], 1)

    # 2. Compute sampling coordinates and check out-of-bounds boundaries
    sampling_grid = (base_grid + norm_flow).permute(0, 2, 3, 1)  # Shape: (B, H, W, 2)
    
    # Create an out-of-bounds mask: pixels mapped outside [-1, 1] are invalid (0.0)
    valid_x = (sampling_grid[..., 0] >= -1.0) & (sampling_grid[..., 0] <= 1.0)
    valid_y = (sampling_grid[..., 1] >= -1.0) & (sampling_grid[..., 1] <= 1.0)
    validity_mask = (valid_x & valid_y).float().unsqueeze(1)  # Shape: (B, 1, H, W)

    # 3. Perform Backward Warping using 'reflection' padding to eliminate edge stretching
    warped_img = F.grid_sample(
        input=tenInput,
        grid=sampling_grid,
        mode='bilinear',
        padding_mode='reflection',
        align_corners=True
    )

    # 4. Forward-Backward Consistency Check (Occlusion Detection)
    if tenFlowBack is not None:
        # Warp the reverse flow using the forward flow
        norm_flow_back = torch.cat([
            tenFlowBack[:, 0:1, :, :] / ((W - 1.0) / 2.0),
            tenFlowBack[:, 1:2, :, :] / ((H - 1.0) / 2.0)
        ], 1)
        
        warped_flow_back = F.grid_sample(
            input=tenFlowBack,
            grid=sampling_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )
        
        # Calculate consistency error: || F_forward(x) + F_backward(x + F_forward(x)) ||_2
        flow_diff = tenFlow + warped_flow_back
        consistency_error = torch.norm(flow_diff, p=2, dim=1, keepdim=True)
        
        # Generate a smooth (soft) validity mask using exponential decay instead of hard thresholding
        # High error -> mask approaches 0 (prevents ghosting); Low error -> mask approaches 1
        fb_mask = torch.exp(-torch.clamp(consistency_error - occlusion_threshold, min=0.0) ** 2)
        validity_mask = validity_mask * fb_mask

    # Apply mask to suppress invalid/ghosted pixels before blending
    clean_warped = warped_img * validity_mask

    if return_mask:
        return clean_warped, validity_mask
    return clean_warped

