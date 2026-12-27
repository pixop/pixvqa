"""Private binary-pipe process utilities for optional PixVQA frame models."""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time


def failure(exc: Exception, metric="cvqa-hdr-nr") -> str:
    """Only stable, bounded tokens cross the control pipe."""
    print(f"pixvqa {metric}: {exc}", file=sys.stderr, flush=True)
    # The file adapter wraps failed upstream imports in PreflightError.
    if isinstance(exc, ImportError) or isinstance(exc.__cause__, ImportError):
        return "missing-runtime"
    from pixvqa_device import DeviceError
    if isinstance(exc, DeviceError):
        return "unsupported-device"
    if (isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in str(exc).lower() or "can't allocate memory" in str(exc).lower()):
        return "out-of-memory"
    message = str(exc).lower()
    if (isinstance(exc, NotImplementedError) or "deterministic implementation" in message
            or "not implemented for" in message or ("operator " in message and "does not exist" in message)):
        return "unsupported-operator"
    if isinstance(exc, FileNotFoundError):
        return "missing-model-files"
    return getattr(exc, "reason", "inference-failed")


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


def run(serve, description, *, profile=False, assets=("repository", "checkpoint")):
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
    with os.fdopen(os.dup(1), "wb") as out:
        os.dup2(2, 1)
        def reply(op, **fields):
            line = "FIPC/3 " + op + "".join(f" {key}={value}" for key, value in fields.items())
            out.write((line + "\n").encode("ascii"))
            out.flush()
        return serve(args, sys.stdin.buffer, reply)
