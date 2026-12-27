"""Private persistent CVQA-HDR-NR backend for the native frame coordinator.

The coordinator owns source color, rectangles, HLG rendering and user-facing
FIPC. This process only sees packed full-range RGB8, one independent example
at a time. Never pool across visual sides or apply the file-only MOS mapping.
"""
from __future__ import annotations

import argparse
import gc
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time


def failure(exc: Exception) -> str:
    """Only stable, bounded tokens cross the control pipe."""
    print(f"pixvqa cvqa-hdr-nr: {exc}", file=sys.stderr, flush=True)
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


class Scorer:
    def __init__(self, repository, checkpoint, profile, requested, threads):
        from pixvqa_cvqahdr import adapter
        from pixvqa_device import resolve_device

        try:
            self.assets = adapter.inspect_assets(repository, checkpoint, profile, pinned=True)
        except adapter.AssetError:
            raise
        except adapter.AdapterError as exc:
            raise adapter.AssetError("asset-verification-failed", str(exc)) from exc
        adapter.configure_deterministic_inference(required=True)
        import torch
        import cv2

        torch.set_num_threads(threads or min(8, os.cpu_count() or 1))
        cv2.setNumThreads(threads or min(4, os.cpu_count() or 1))
        self.calibration = adapter.load_calibration(profile)
        module, official = adapter.import_official(repository)
        self.logistic = official.logistic_func
        self.transform = adapter.FrameTransform()
        # MPS needs cross-device qualification on real hardware before opt-in.
        qualified = ("cpu", "cuda")
        selected = resolve_device(requested, torch, qualified=qualified)
        # Cache the reason an automatic request could reuse this CPU model,
        # even if the first request forced CPU. Explicit jobs omit it on FIPC.
        self.fallback = "none"
        if selected == "cpu" and (requested == "auto" or resolve_device("auto", torch, qualified=qualified) == "cpu"):
            self.fallback = "no-accelerator"

        def probe(name):
            self.device = torch.device(name)
            # OpenCLIP builds an empty backbone before strict state_dict loading.
            # Its initialization warning would suggest a random model was used.
            def skip_empty_backbone(record):
                return not record.getMessage().startswith(
                    "No pretrained weights loaded for model 'ViT-B-16-SigLIP2-384'")
            logger = logging.getLogger()
            logger.addFilter(skip_empty_backbone)
            try:
                self.model = adapter.load_model(module, checkpoint, self.device, torch)
            finally:
                logger.removeFilter(skip_empty_backbone)
            # Exercise preprocessing, every operator, the hook and calibration.
            self.score(bytes(3 * 32 * 32), 32, 32)

        try:
            probe(selected)
            return
        except Exception as exc:
            if requested != "auto" or selected == "cpu":
                raise
            self.fallback = failure(exc)
        # Release the failed model and the exception traceback before retrying.
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        probe("cpu")

    def score(self, data: bytes, width: int, height: int) -> tuple[float, float]:
        import numpy as np
        import torch
        from pixvqa_cvqahdr.adapter import calibrate, forward_with_samples

        rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        tensor = self.transform(rgb)
        # Always [batch=1, time=1, C, H, W]. This also keeps single-sided
        # and paired requests on exactly the same FP32 kernels.
        batch = tensor[None, None].to(self.device)
        _, raw, samples, parity = forward_with_samples(self.model, batch, torch)
        if not parity or samples != [raw]:
            raise RuntimeError("single-frame quality1 disagrees with model pooling")
        value, = calibrate(samples, self.calibration, self.logistic)
        if not math.isfinite(raw) or not math.isfinite(value):
            raise RuntimeError("nonfinite prediction")
        return raw, value

    def pool(self, data: bytes) -> tuple[float, float]:
        import numpy as np
        import torch
        from pixvqa_cvqahdr.adapter import calibrate, pool_raw

        # The coordinator returns only verified raw quality1 samples for
        # one side. No frame history lives in this persistent process.
        samples = np.frombuffer(data, dtype="=f4").copy()
        raw = pool_raw(samples, torch)
        value, = calibrate([raw], self.calibration, self.logistic)
        if not math.isfinite(raw) or not math.isfinite(value):
            raise RuntimeError("nonfinite pool")
        return raw, value

    def memory(self):
        import torch
        from pixvqa_device import peak_rss_bytes

        cuda = self.device.type == "cuda"
        return dict(rss=peak_rss_bytes() or 0,
                    allocated=torch.cuda.max_memory_allocated(self.device) if cuda else 0,
                    reserved=torch.cuda.max_memory_reserved(self.device) if cuda else 0)


def serve(args, source, out):
    def reply(op, **fields):
        line = "FIPC/3 " + op + "".join(f" {key}={value}" for key, value in fields.items())
        out.write((line + "\n").encode("ascii"))
        out.flush()

    try:
        scorer = Scorer(args.repository, args.checkpoint, args.profile, args.device, args.threads)
    except Exception as exc:
        reply("ERROR", reason=failure(exc))
        return 1
    reply("LOADED", device=scorer.device.type, fallback=scorer.fallback,
          revision=scorer.assets["upstream"]["actual_commit"], **scorer.assets["hashes"], **scorer.memory())
    while True:
        line = source.readline(65)
        if not line:
            return 0
        if not line.endswith(b"\n") or len(line) > 64:
            raise ValueError("invalid input header")
        if line.startswith(b"POOL "):
            count = int(line.split()[1])
            if not 2 <= count <= 1000000:
                raise ValueError("invalid pool length")
            data = source.read(4 * count)
            if len(data) != 4 * count:
                raise EOFError("short pool input")
            try:
                raw, value = scorer.pool(data)
                reply("VALUE", raw=raw, value=value, **scorer.memory())
            except Exception as exc:
                reply("ERROR", reason=failure(exc))
            finally:
                del data
            continue
        op, w, h = line.split()
        width, height = int(w), int(h)
        if (op != b"RGB" or min(width, height) < 1 or max(width, height) > 8192
                or width * height > 4096 * 2160 or max(width, height) > 32 * min(width, height)):
            raise ValueError("invalid input geometry")
        n = width * height * 3
        data = source.read(n)
        if len(data) != n:
            raise EOFError("short RGB input")
        try:
            raw, value = scorer.score(data, width, height)
            reply("VALUE", raw=raw, value=value, **scorer.memory())
        except Exception as exc:
            reply("ERROR", reason=failure(exc))
        finally:
            del data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repository", "checkpoint", "profile", "device"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--parent", required=True, type=int)
    args = parser.parse_args()
    # The coordinator runs this script by absolute path with -E. Prefer its own adapter.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
        return serve(args, sys.stdin.buffer, out)


if __name__ == "__main__":
    raise SystemExit(main())
