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

    def load_pretrained(self, impl: str, ckpt_path: str):
        """Load pretrained weights into the RIFE model instance."""
        # Automatically select device (CUDA if available, otherwise CPU with fallback handling)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # If CUDA is strictly required by the underlying RIFE repository, warn the user
        if not torch.cuda.is_available():
            print("[WARNING] CUDA is not available. Some RIFE implementations may fail on CPU.")

        module_name, class_name = impl.split(":")
        mod = importlib.import_module(module_name)
        ctor: Callable = getattr(mod, class_name)
        
        try:
            # Instantiate the RIFE model
            model = ctor()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            # Move model or its inner sub-modules to target device
            if hasattr(model, "to") and callable(model.to):
                model = model.to(self.device)
            else:
                for attr_name in ("flownet", "net", "vgg", "model"):
                    sub = getattr(model, attr_name, None)
                    if sub is not None and hasattr(sub, "to") and callable(sub.to):
                        setattr(model, attr_name, sub.to(self.device))
                if hasattr(model, "device"):
                    model.device = self.device

            if ckpt_path:
                checkpoint = torch.load(ckpt_path, map_location=self.device)
                if isinstance(checkpoint, dict):
                    state_dict = (
                        checkpoint.get("model_state_dict")
                        or checkpoint.get("state_dict")
                        or checkpoint
                    )
                else:
                    state_dict = checkpoint

                if hasattr(model, "load_state_dict") and callable(model.load_state_dict):
                    model.load_state_dict(state_dict)
                elif hasattr(model, "load_model") and callable(model.load_model):
                    ckpt_arg = os.path.dirname(ckpt_path) if os.path.isfile(ckpt_path) else ckpt_path
                    model.load_model(ckpt_arg)

            if hasattr(model, "eval") and callable(model.eval):
                model.eval()
            elif hasattr(model, "flownet") and hasattr(model.flownet, "eval"):
                model.flownet.eval()

            self.model = model
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Failed during RIFE constructor instantiation for {impl}. Error: {e}")
            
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