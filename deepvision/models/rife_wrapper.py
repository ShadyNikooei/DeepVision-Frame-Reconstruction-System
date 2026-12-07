"""
RIFE wrapper with two interchangeable backends:
  1) DummyAverageInterpolator – for pipeline sanity-check (no DL)
  2) Real RIFE – plug any third-party RIFE implementation without modifying the pipeline

USAGE (Real RIFE):
    from deepvision.models.rife_wrapper import RIFEInterpolator
    rife = RIFEInterpolator().load_pretrained(
        impl="some_repo.rife:RIFE",   # module:Class path
        ckpt_path="weights/rife.pth"  # optional; depends on the chosen repo
    )

The wrapper standardizes the interface to `.interpolate(img0, img1, t)`.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Callable
import importlib
import os
import torch
import torch.nn as nn

class DummyAverageInterpolator(nn.Module):
    """A non-DL baseline to validate the pipeline.
    It simply averages the two input frames in RGB space.
    DO NOT use for results – just to check the I/O path works.
    """
    def forward(self, img0: torch.Tensor, img1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # img0/img1: (1,3,H,W) in [0,1]; t: (1,) in [0,1]
        return (img0 + img1) * 0.5

@dataclass
class RIFEInterpolator:
    device: Optional[str] = None

    def __post_init__(self):
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None

    def load_pretrained(self, impl: Optional[str] = None, ckpt_path: Optional[str] = None) -> "RIFEInterpolator":
        """Load a real RIFE model (preferred) or fall back to the dummy interpolator.

        Args:
            impl: A string like "package.sub.module:ClassName" that constructs the model.
            ckpt_path: Optional path to a checkpoint file (depends on the chosen implementation).
        """
        if impl is None:
            # Fallback: dummy interpolator (so the pipeline runs even without DL)
            self.model = DummyAverageInterpolator().to(self.device).eval()
            return self

        # Dynamically import the user's chosen RIFE implementation
        # Dynamically import the user's chosen RIFE implementation
        module_name, class_name = impl.split(":")
        mod = importlib.import_module(module_name)
        ctor: Callable = getattr(mod, class_name)
        
        try:
            model = ctor()
        except Exception as e:
            # Print full exception details for debugging the RIFE constructor
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Failed during RIFE constructor instantiation for {impl}. Error: {e}")
        
        model = ctor()

        # Load weights safely depending on the repository structure and checkpoint path
        if ckpt_path is not None:
            if hasattr(model, 'load_model'):
                # For standard RIFE repositories that load from a directory containing flownet.pkl
                model_dir = os.path.dirname(ckpt_path)
                model.load_model(model_dir)
            else:
                # Fallback to standard state_dict loading for custom checkpoints
                state_dict = torch.load(ckpt_path, map_location='cpu')
                if isinstance(state_dict, dict):
                    state_dict = state_dict.get("state_dict", state_dict.get("net", state_dict))
                
                if hasattr(model, 'load_state_dict'):
                    model.load_state_dict(state_dict, strict=False)
                elif hasattr(model, 'net') and hasattr(model.net, 'load_state_dict'):
                    model.net.load_state_dict(state_dict, strict=False)

        self.model = model
        
        # Ensure model is safely moved to the target device and set to evaluation mode
        if hasattr(self.model, 'to'):
            try:
                self.model = self.model.to(self.device)
            except Exception:
                pass
        if hasattr(self.model, 'eval'):
            try:
                self.model.eval()
            except Exception:
                pass
                
        return self

    @torch.inference_mode()
    def interpolate(self, img0: torch.Tensor, img1: torch.Tensor, t: float = 0.5) -> torch.Tensor:
        """Interpolate a single intermediate frame between img0 and img1.

        Args:
            img0, img1: Tensors with shape (1,3,H,W), RGB, float32, range [0,1]
            t: a float in [0,1] where 0.5 is the middle frame
        Returns:
            Tensor with shape (1,3,H,W), RGB in [0,1]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_pretrained() first.")
            
        # Move input tensors to the configured computing device
        img0 = img0.to(self.device)
        img1 = img1.to(self.device)
        
        # 1. Handle Dummy Interpolator separately (supports explicit time tensor 't')
        if isinstance(self.model, DummyAverageInterpolator):
            t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
            out = self.model.forward(img0, img1, t_tensor)
        else:
            out = None
            tried_methods = []
            
            # 2. Try standard RIFE execution methods dynamically
            for method_name in ['inference', 'update', 'forward']:
                if hasattr(self.model, method_name):
                    method = getattr(self.model, method_name)
                    if callable(method):
                        try:
                            tried_methods.append(method_name)
                            # Attempt execution with scale parameter
                            out = method(img0, img1, scale=1)
                            break
                        except TypeError:
                            try:
                                # Fallback execution without scale parameter
                                out = method(img0, img1)
                                break
                            except Exception:
                                pass
                        except Exception:
                            pass

            # 3. Check inner sub-modules (e.g., .net, .flownet) if the main model method failed
            if out is None:
                for sub_attr in ['net', 'flownet', 'model']:
                    if hasattr(self.model, sub_attr):
                        sub_model = getattr(self.model, sub_attr)
                        for method_name in ['inference', 'forward', 'update']:
                            if hasattr(sub_model, method_name):
                                try:
                                    tried_methods.append(f"{sub_attr}.{method_name}")
                                    out = getattr(sub_model, method_name)(img0, img1)
                                    break
                                except Exception:
                                    pass
                        if out is not None:
                            break

            # 4. Raise error with detailed diagnostics if all methods fail
            if out is None:
                available_attrs = [attr for attr in dir(self.model) if not attr.startswith('_')]
                raise RuntimeError(
                    f"Could not find a working execution method on RIFE model. "
                    f"Tried methods: {tried_methods}. Available attributes: {available_attrs}"
                )

        # Ensure valid pixel value range [0, 1] and return the output tensor
        return out.clamp(0.0, 1.0)