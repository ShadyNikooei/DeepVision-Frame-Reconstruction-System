import argparse
from deepvision.utils.io import read_video_frames, write_video_frames, get_fps
from deepvision.utils.seed import set_seed

# Model Wrappers and Pipeline Modules
from deepvision.models.rife_wrapper import RIFEInterpolator
from deepvision.models.adaptive_interpolator import AdaptiveInterpolator 
from deepvision.pipelines.interpolate import interpolate_video_frames
from deepvision.models.optical_flow_wrapper import OpticalFlowInterpolator 

def main():
    parser = argparse.ArgumentParser(description='Autonomous Hybrid Video Frame Interpolation System.')
    
    # Required I/O arguments
    parser.add_argument('--input', required=True, help='Path to the input video file.')
    parser.add_argument('--output', required=True, help='Path to save the output MP4 video.')
    parser.add_argument('--num-intermediate', type=int, default=1, help='Number of in-between frames to generate per pair.')
    
    # Deep Learning (RIFE) configuration arguments
    parser.add_argument('--impl', type=str, default=None, help='RIFE implementation as module:Class (e.g., repo.rife:RIFE).')
    parser.add_argument('--ckpt', type=str, default=None, help='Optional checkpoint path for the RIFE model.')
    
    # Legacy static threshold arguments (commented out in favor of dynamic thresholding)
    # parser.add_argument('--adaptive', action='store_true', help='Use the Adaptive Interpolator (Flow vs. RIFE).')
    # parser.add_argument('--motion-threshold', type=float, default=5.0, help='Motion magnitude threshold for adaptive switching.')
    
    # Debugging override flag
    parser.add_argument('--use-flow', action='store_true', help='Force using pure classical Optical Flow instead of hybrid system.') 
    
    # Reproducibility seed
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Set random seed for consistency
    set_seed(args.seed)

    # Read video properties and frames
    fps = get_fps(args.input)
    frames = read_video_frames(args.input)

    # --- Interpolator Selection Logic ---
    if args.use_flow:
        print("Forcing pure classical Optical Flow interpolator...")
        interpolator = OpticalFlowInterpolator().load_pretrained()
    # elif args.adaptive:
    #     # Legacy manual threshold switching
    #     print(f"Using the Adaptive Switching System (Flow / RIFE) with threshold={args.motion_threshold}...")
    #     interpolator = AdaptiveInterpolator(
    #         rife_impl=args.impl, 
    #         rife_ckpt=args.ckpt, 
    #         motion_threshold=args.motion_threshold
    #     )
    else:
        print("Initializing autonomous adaptive hybrid system (dynamic scene analysis active)...")
        interpolator = AdaptiveInterpolator(
            rife_impl=args.impl, 
            rife_ckpt=args.ckpt
        )
    # ------------------------------------

    # Generate interpolated frames using the selected model
    out_frames = interpolate_video_frames(frames, interpolator, num_intermediate=args.num_intermediate)

    # Compute target frame rate and write output video
    new_fps = fps * (args.num_intermediate + 1)
    write_video_frames(args.output, out_frames, new_fps)
    print(f"Successfully saved output video to: {args.output} at {new_fps:.2f} FPS")

if __name__ == '__main__':
    main()