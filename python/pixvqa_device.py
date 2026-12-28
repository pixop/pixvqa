"""Compute-device selection shared by the PixVQA learned-metric adapters.

Hardware visibility and per-model qualification are separate. Existing file
adapters accept auto, cpu and cuda. An adapter opting into the extended
contract must supply its qualified devices explicitly.
"""

from __future__ import annotations

import os
import platform
import sys

DEVICE_CHOICES = ("auto", "cpu", "cuda")


class DeviceError(Exception):
    pass


def available_devices(torch) -> tuple[str, ...]:
    """Report runtime visibility only. Do not import Torch or load a model."""
    devices = ["cpu"]
    backends = getattr(torch, "backends", None)
    for name, backend in (("cuda", getattr(torch, "cuda", None)), ("mps", getattr(backends, "mps", None))):
        if name == "cuda" and getattr(getattr(torch, "version", None), "hip", None):
            continue  # ROCm exposes the CUDA API, but needs separate qualification.
        probe = getattr(backend, "is_available", None)
        try:
            if probe and probe():
                devices.append(name)
        except (RuntimeError, OSError):
            # A broken accelerator must not disable independent CPU inference.
            continue
    return tuple(devices)


def resolve_device(requested: str, torch, *, qualified: tuple[str, ...] | None = None) -> str:
    if qualified is None and requested not in DEVICE_CHOICES:
        raise DeviceError(f"unsupported device {requested!r}; use auto, cpu, or cuda")
    if qualified is None:
        qualified = ("cpu", "cuda")
    if requested not in ("auto", "cpu", "gpu", "cuda", "mps"):
        raise DeviceError(f"unknown device {requested!r}")
    if requested == "cpu" and "cpu" in qualified:
        return "cpu"
    visible = available_devices(torch)
    candidates = {"auto": ("cuda", "mps", "cpu"), "gpu": ("cuda", "mps")}.get(requested, (requested,))
    for device in candidates:
        if device in qualified and device in visible:
            return device
    if requested == "cuda" and "cuda" in qualified:
        raise DeviceError(
            f"CUDA was requested but PyTorch {getattr(torch, '__version__', 'unknown')} "
            f"(CUDA build {getattr(getattr(torch, 'version', None), 'cuda', None)}) "
            "reports no CUDA device; not falling back to CPU"
        )
    raise DeviceError(f"{requested} is unavailable for this model "
                      f"(qualified {','.join(qualified)}, visible {','.join(visible)})")


def resolve_frame_device(requested: str, torch) -> str:
    """Experimental MPS is opt-in. Keep auto and gpu on their CUDA policy."""
    if requested == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise DeviceError("disable PYTORCH_ENABLE_MPS_FALLBACK for explicit MPS inference")
        return resolve_device(requested, torch, qualified=("mps",))
    return resolve_device(requested, torch, qualified=("cpu", "cuda"))


def auto_notice(requested: str, effective: str) -> str | None:
    if requested == "auto" and effective == "cpu":
        return "no CUDA device is visible to PyTorch; auto selected cpu"
    return None


def device_record(requested: str, effective: str, torch) -> dict:
    record = {
        "requested": requested, "effective": effective,
        "python": platform.python_version(), "platform": platform.platform(),
    }
    if torch is None:
        return record
    visible = available_devices(torch)
    record.update({
        "torch_version": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "cuda_available": "cuda" in visible, "mps_available": "mps" in visible,
        "cpu_threads": torch.get_num_threads(),
    })
    if effective == "cuda":
        props = torch.cuda.get_device_properties(0)
        record["gpu"] = {
            "name": props.name, "capability": [props.major, props.minor],
            "total_memory_bytes": props.total_memory, "cudnn": torch.backends.cudnn.version(),
        }
    return record


def peak_rss_bytes(children: bool = False) -> int | None:
    """Peak resident set size of this process or its reaped children; None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    who = resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(who).ru_maxrss * scale
