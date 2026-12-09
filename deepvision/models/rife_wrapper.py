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
            return self.model.forward(img0, img1, t_tensor).clamp(0.0, 1.0)

        _, _, orig_h, orig_w = img0.shape
        pad_h = (64 - orig_h % 64) % 64
        pad_w = (64 - orig_w % 64) % 64

        a = torch.nn.functional.pad(img0, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else img0
        b = torch.nn.functional.pad(img1, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else img1
        imgs = torch.cat((a, b), dim=1)

        def _extract_rife_frame(res):
            # Practical_RIFE Flownet returns (flow_list, mask, merged_list, ...)
            if isinstance(res, (tuple, list)) and len(res) >= 3:
                merged = res[2]
                if isinstance(merged, (tuple, list)) and len(merged) > 0:
                    last_frame = merged[-1]
                    if isinstance(last_frame, torch.Tensor) and last_frame.ndim == 4 and last_frame.shape[1] == 3:
                        return last_frame
                if isinstance(merged, torch.Tensor) and merged.ndim == 4 and merged.shape[1] == 3:
                    return merged

            if isinstance(res, torch.Tensor) and res.ndim == 4 and res.shape[1] == 3:
                return res

            if isinstance(res, (tuple, list)):
                for item in reversed(res):
                    found = _extract_rife_frame(item)
                    if found is not None:
                        return found
            return None

        flownet = getattr(self.model, "flownet", None)
        if flownet is not None and callable(flownet):
            ts_tensor = torch.full(
                (a.shape[0], 1, a.shape[2], a.shape[3]),
                float(t),
                device=self.device,
                dtype=a.dtype,
            )
            call_variants = [
                lambda: flownet(imgs, timestep=ts_tensor, scale=[8, 4, 2, 1, 1], training=False, distill=False),
                lambda: flownet(imgs, timestep=float(t), scale=[8, 4, 2, 1, 1], training=False, distill=False),
                lambda: flownet(imgs, ts_tensor, [8, 4, 2, 1, 1], False, False),
                lambda: flownet(imgs, float(t), [8, 4, 2, 1, 1], False, False),
            ]
            errors = []
            for fn in call_variants:
                try:
                    out = fn()
                    frame = _extract_rife_frame(out)
                    if frame is not None:
                        frame = frame[:, :, :orig_h, :orig_w]
                        return frame.clamp(0.0, 1.0)
                except Exception as e:
                    errors.append(str(e))

            raise RuntimeError(f"Flownet execution failed: {' | '.join(dict.fromkeys(errors))}")

        raise RuntimeError("RIFE flownet attribute is missing or not callable.")