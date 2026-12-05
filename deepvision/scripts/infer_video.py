import argparse
from deepvision.utils.io import read_video_frames, write_video_frames, get_fps
from deepvision.utils.seed import set_seed
<<<<<<< HEAD

=======
>>>>>>> d40a531cba3a7b34245003330b161d6a508b2947
# Model Wrappers
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.adaptive_interpolator import AdaptiveInterpolator 
from deepvision.pipelines.interpolate import interpolate_video_frames
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator 

def main():
<<<<<<< HEAD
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
=======
    p = argparse.ArgumentParser(description='Video Frame Interpolation using RIFE, Optical Flow, or the Adaptive Switcher.')
    p.add_argument('--input', required=True, help='Path to input video (e.g., incomplete video).')
    p.add_argument('--output', required=True, help='Path to output MP4.')
    p.add_argument('--num-intermediate', type=int, default=1, help='Number of in-between frames to generate per pair.')
    
    # Deep Learning Model arguments
    p.add_argument('--impl', type=str, default=None, help='RIFE impl as module:Class for dynamic loading (e.g., some_repo.rife:RIFE).')
    p.add_argument('--ckpt', type=str, default=None, help='Optional checkpoint path for the chosen impl.')
    
    # Innovation arguments (Flow / Adaptive Switch)
    p.add_argument('--adaptive', action='store_true', help='Use the Adaptive Interpolator (Flow vs. RIFE).') 
    p.add_argument('--use-flow', action='store_true', help='Use only the classic Optical Flow Interpolator.') 
    p.add_argument('--motion-threshold', type=float, default=5.0, help='Motion magnitude threshold for adaptive switching.')
    
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)

>>>>>>> d40a531cba3a7b34245003330b161d6a508b2947
    fps = get_fps(args.input)
    frames = read_video_frames(args.input)

    # ------------------ Interpolator Selection Logic ------------------
    if args.use_flow:
<<<<<<< HEAD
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
=======
        print("Using pure Classic Optical Flow Interpolator (your method)...")
        interpolator = OpticalFlowInterpolator().load_pretrained()
    elif args.adaptive:
        print(f"Using the Adaptive Switching System (Flow / RIFE) with threshold={args.motion_threshold}...")
        interpolator = AdaptiveInterpolator(
            rife_impl=args.impl, 
            rife_ckpt=args.ckpt, 
            motion_threshold=args.motion_threshold
        )
    else:
        print("Using RIFE (Deep Learning) or Dummy Interpolator...")
        interpolator = RIFEInterpolator().load_pretrained(impl=args.impl, ckpt_path=args.ckpt)
    # ---------------------------------------------------------------------

    out_frames = interpolate_video_frames(frames, interpolator, num_intermediate=args.num_intermediate)

    # Calculate new FPS: FPS * (num_intermediate + 1)
    new_fps = fps * (args.num_intermediate + 1)
    write_video_frames(args.output, out_frames, new_fps)
    print(f"Saved: {args.output} at {new_fps:.2f} FPS")
>>>>>>> d40a531cba3a7b34245003330b161d6a508b2947

if __name__ == '__main__':
    main()