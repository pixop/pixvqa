"""Private binary-pipe process utilities for optional PixVQA frame models."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import re
import sys
import threading
import time


class FrameError(RuntimeError):
    """A model failure with a public reason code and a private diagnostic."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _runtime_failure(exc: RuntimeError) -> str:
    # Some PyTorch builds report missing kernels or allocator failures only
    # as RuntimeError. The text is diagnostic input, never a wire value.
    message = str(exc).lower()
    if "out of memory" in message or "can't allocate memory" in message:
        return "out-of-memory"
    if ("deterministic implementation" in message or "not implemented for" in message
            or ("operator " in message and "does not exist" in message)):
        return "unsupported-operator"
    return "inference-failed"


def failure(exc: Exception, metric="cvqa-hdr-nr") -> str:
    """Only PixVQA exceptions can supply a reason. Keep library details on stderr."""
    from pixvqa_device import DeviceError

    print(f"pixvqa {metric}: {exc}", file=sys.stderr, flush=True)
    if isinstance(exc, FrameError):
        if isinstance(exc.code, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", exc.code) and exc.code != "none":
            return exc.code
        return "inference-failed"
    if isinstance(exc, ImportError) or isinstance(exc.__cause__, ImportError):
        return "missing-runtime"
    if isinstance(exc, DeviceError):
        return "unsupported-device"
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return "out-of-memory"
    if isinstance(exc, NotImplementedError):
        return "unsupported-operator"
    if isinstance(exc, FileNotFoundError):
        return "missing-model-files"
    if isinstance(exc, RuntimeError):
        return _runtime_failure(exc)
    return "inference-failed"


def model_binding(requested, device, fallback):
    """Describe the loaded model and its eligibility for later automatic jobs."""
    import torch
    from pixvqa_device import resolve_frame_device

    reusable = device.type == "cuda" or requested == "auto"
    if device.type == "cpu":
        # Explicit CPU loads may be reused only if auto would also choose CPU.
        reusable = requested == "auto" or resolve_frame_device("auto", torch) == "cpu"
        if reusable and fallback == "none":
            fallback = "no-accelerator"
    return {"device": device.type, "fallback": fallback, "auto-reuse": "yes" if reusable else "no"}


def model_commands(source, reply, set_threads):
    """Apply changes between jobs, before the next image or START."""
    while line := source.readline(65):
        if not line.endswith(b"\n") or len(line) > 64:
            raise ValueError("invalid input header")
        if not line.startswith(b"THREADS "):
            yield line
            continue
        threads = int(line.split(maxsplit=1)[1])
        if not 0 <= threads <= 256:
            raise ValueError("invalid thread budget")
        set_threads(threads)
        reply("OK")


def memory(device):
    import torch
    from pixvqa_device import peak_rss_bytes

    cuda = device.type == "cuda"
    return dict(rss=peak_rss_bytes() or 0,
                allocated=torch.cuda.max_memory_allocated(device) if cuda else 0,
                reserved=torch.cuda.max_memory_reserved(device) if cuda else 0)


def read_rgb(source, width, height):
    if (min(width, height) < 1 or max(width, height) > 8192
            or width * height > 4096 * 2160 or max(width, height) > 32 * min(width, height)):
        raise ValueError("invalid input geometry")
    n = width * height * 3
    data = source.read(n)
    if len(data) != n:
        raise EOFError("short RGB input")
    return data


def private_dlls():
    """Make the private C++ runtime available to native Python extensions."""
    if os.name == "nt":
        ai = Path(__file__).resolve().parents[3] / "ai"
        if Path(sys.prefix).resolve() in (ai / "env", ai / "regression"):
            return os.add_dll_directory(str(ai / "env/Scripts"))
    return nullcontext()


def configure_private_runtime():
    # Keep model and font caches private after setup too, including when
    # a desktop client launches the worker with its own environment.
    runtime = Path(sys.prefix).resolve()
    if runtime == Path(__file__).resolve().parents[3] / "ai/env":
        cache = runtime.parent / "cache"
        os.environ.update(MPLCONFIGDIR=str(cache / "matplotlib"), HF_HOME=str(cache / "huggingface"),
                          TORCH_HOME=str(cache / "torch"), MPLBACKEND="Agg", HF_HUB_OFFLINE="1")


def run(serve, description, *, profile=False, assets=("repository", "checkpoint")):
    configure_private_runtime()
    parser = argparse.ArgumentParser(description=description)
    for key in (*assets, "device"):
        parser.add_argument("--" + key, required=True)
    if profile:
        parser.add_argument("--profile", required=True)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--parent", required=True, type=int)
    args = parser.parse_args()
    if os.name == "posix":
        # A forced player shutdown can kill the coordinator mid-inference.
        def watch_parent():
            while os.getppid() == args.parent:
                time.sleep(0.25)
            os._exit(1)
        threading.Thread(target=watch_parent, daemon=True).start()

    # Third-party prints, including native stdout, cannot corrupt the pipe.
    with private_dlls(), os.fdopen(os.dup(1), "wb") as out:
        os.dup2(2, 1)
        def reply(op, **fields):
            line = "FIPC/3 " + op + "".join(f" {key}={value}" for key, value in fields.items())
            out.write((line + "\n").encode("ascii"))
            out.flush()
        return serve(args, sys.stdin.buffer, reply)
