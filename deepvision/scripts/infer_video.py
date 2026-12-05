import argparse
from deepvision.utils.io import read_video_frames, write_video_frames, get_fps
from deepvision.utils.seed import set_seed

# Model Wrappers
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.adaptive_interpolator import AdaptiveInterpolator 
from deepvision.pipelines.interpolate import interpolate_video_frames
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator 

def main():
    # Initialize argument parser for video frame interpolation configurations
    p = argparse.ArgumentParser(description='Autonomous Hybrid Video Frame Interpolation.')
    
    # Required I/O arguments
    p.add_argument('--input', required=True, help='Path to the input video (e.g., incomplete or low-FPS video).')
    p.add_argument('--output', required=True, help='Path to save the output MP4 video.')
    p.add_argument('--num-intermediate', type=int, default=1, help='Number of in-between frames to generate per frame pair.')
    
    # Deep Learning (RIFE) model arguments for dynamic loading
    p.add_argument('--impl', type=str, default=None, help='RIFE implementation as module:Class (e.g., some_repo.rife:RIFE).')
    p.add_argument('--ckpt', type=str, default=None, help='Optional checkpoint path for the chosen RIFE implementation.')
    
    # Pipeline operation flags (optional overrides for debugging or forcing pure classical mode)
    p.add_argument('--use-flow', action='store_true', help='Force using only the classic Optical Flow Interpolator.') 
    
    # Reproducibility seed
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    # Set random seed for consistent behavior
    set_seed(args.seed)

    # Read video properties and frames
    fps = get_fps(args.input)
    frames = read_video_frames(args.input)

    # ------------------ Interpolator Selection Logic ------------------
    if args.use_flow:
        print("Forcing pure Classic Optical Flow Interpolator...")
        interpolator = OpticalFlowInterpolator().load_pretrained()
    else:
        # Default behavior: Use the Autonomous Adaptive Hybrid System with dynamic per-frame thresholds
        print("Initializing Autonomous Adaptive Hybrid Switching System (Dynamic Scene Analysis)...")
        interpolator = AdaptiveInterpolator(
            rife_impl=args.impl, 
            rife_ckpt=args.ckpt
        )
    # ---------------------------------------------------------------------

    # Generate interpolated frames through the selected model
    out_frames = interpolate_video_frames(frames, interpolator, num_intermediate=args.num_intermediate)

    # Calculate new target FPS based on the number of intermediate frames added
    new_fps = fps * (args.num_intermediate + 1)
    
    # Write the resulting frames to the target output path
    write_video_frames(args.output, out_frames, new_fps)
    print(f"Successfully saved output video to: {args.output} at {new_fps:.2f} FPS")

if __name__ == '__main__':
    main()