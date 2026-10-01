"""Compatibility helpers for older Jetson PyTorch/Python installations."""
from contextlib import contextmanager
import inspect
import torch


def inference_context():
    factory = getattr(torch, "inference_mode", torch.no_grad)
    return factory()


@contextmanager
def autocast_context(device, precision):
    if str(device).startswith("cuda") and precision == "amp":
        if hasattr(torch, "autocast"):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                yield
        elif hasattr(torch.cuda, "amp"):
            with torch.cuda.amp.autocast():
                yield
        else:
            raise RuntimeError("AMP unavailable in this PyTorch; use --precision fp32")
    else:
        yield


def load_checkpoint(path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    # Older torch lacks weights_only: only load the trusted bundled checkpoint.
    return torch.load(str(path), **kwargs)
