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
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_pretrained() first.")

        img0 = img0.to(self.device)
        img1 = img1.to(self.device)

        if isinstance(self.model, DummyAverageInterpolator):
            t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
            out = self.model.forward(img0, img1, t_tensor)
            return out.clamp(0.0, 1.0)

        def _extract_frame(res):
            if isinstance(res, torch.Tensor):
                return res
            if isinstance(res, (tuple, list)):
                for item in reversed(res):
                    if isinstance(item, torch.Tensor) and item.ndim == 4 and item.shape[1] == 3:
                        return item
                for item in reversed(res):
                    if isinstance(item, torch.Tensor):
                        return item
            return None

        imgs = torch.cat((img0, img1), dim=1)
        errors = []

        # 1. Try Practical_RIFE Model.update(imgs, training=False)
        if hasattr(self.model, "update") and callable(self.model.update):
            for call_fn in (
                lambda: self.model.update(imgs, training=False),
                lambda: self.model.update(imgs),
            ):
                try:
                    frame = _extract_frame(call_fn())
                    if frame is not None:
                        return frame.clamp(0.0, 1.0)
                except Exception as e:
                    errors.append(f"update: {e}")

        # 2. Try flownet directly with concatenated input and timestep
        flownet = getattr(self.model, "flownet", None)
        if flownet is not None and callable(flownet):
            for call_fn in (
                lambda: flownet(imgs, timestep=t, scale=[4, 2, 1]),
                lambda: flownet(imgs, t, [4, 2, 1]),
                lambda: flownet(imgs),
            ):
                try:
                    frame = _extract_frame(call_fn())
                    if frame is not None:
                        return frame.clamp(0.0, 1.0)
                except Exception as e:
                    errors.append(f"flownet: {e}")

        # 3. Fallback to standard inference / forward methods
        for method_name in ("inference", "forward"):
            method = getattr(self.model, method_name, None)
            if callable(method):
                for call_fn in (
                    lambda m=method: m(img0, img1, scale=1),
                    lambda m=method: m(img0, img1),
                    lambda m=method: m(imgs),
                ):
                    try:
                        frame = _extract_frame(call_fn())
                        if frame is not None:
                            return frame.clamp(0.0, 1.0)
                    except Exception as e:
                        errors.append(f"{method_name}: {e}")

        available_attrs = [attr for attr in dir(self.model) if not attr.startswith("_")]
        raise RuntimeError(
            f"Could not execute RIFE model. Details: {' | '.join(errors)}. Available attributes: {available_attrs}"
        )