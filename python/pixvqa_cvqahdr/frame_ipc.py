"""Private persistent CVQA-HDR-NR backend for the native frame coordinator.

The coordinator owns source color, rectangles, HLG rendering and user-facing
FIPC. This process only sees packed full-range RGB8, one independent example
at a time. A pool is always for one visual side. Only complete pools can
request a companion MOS estimate.
"""
from __future__ import annotations

import gc
import logging
import math
import os
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_frame import FrameError, failure, memory, read_rgb, run


class Scorer:
    def __init__(self, repository, checkpoint, profile, requested, threads):
        from pixvqa_cvqahdr import adapter
        from pixvqa_device import resolve_frame_device

        try:
            self.assets = adapter.inspect_assets(repository, checkpoint, profile, pinned=True)
        except adapter.AssetError as exc:
            raise FrameError(exc.reason, str(exc)) from exc
        except adapter.AdapterError as exc:
            raise FrameError("asset-verification-failed", str(exc)) from exc
        adapter.configure_deterministic_inference(required=True)
        import torch
        import cv2

        torch.set_num_threads(threads or min(8, os.cpu_count() or 1))
        cv2.setNumThreads(threads or min(4, os.cpu_count() or 1))
        self.calibration = adapter.load_calibration(profile)
        module, official = adapter.import_official(repository)
        self.logistic = official.logistic_func
        self.transform = adapter.FrameTransform()
        selected = resolve_frame_device(requested, torch)
        # Cache the reason an automatic request could reuse this CPU model,
        # even if the first request forced CPU. Explicit jobs omit it on FIPC.
        self.fallback = "none"
        if selected == "cpu" and (requested == "auto" or resolve_frame_device("auto", torch) == "cpu"):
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
        outputs, raw, samples, parity = forward_with_samples(self.model, batch, torch)
        if outputs[0].device != batch.device:
            raise RuntimeError("CVQA output device mismatch")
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
        return memory(self.device)


def pooled_mos(value: float, transfer: str, height: int) -> dict:
    # adapter.inspect_assets(pinned=True) has already verified the upstream
    # revision, clean NR sources and both weight and profile hashes.
    try:
        from pixvqa_cvqahdr.mos_calibration import predict_sequence_mos
        result = predict_sequence_mos(value, transfer=transfer, encoded_height=height)
        return {"estimated-mos": result.estimate, "mos-method": result.method,
                "mos-version": result.version}
    except (ImportError, ValueError, ArithmeticError):
        # A missing/damaged optional calibrator must not discard a good pool.
        logging.exception("CVQA MOS calibration unavailable")
        return {}


def serve(args, source, reply):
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
            fields = line.split()
            if len(fields) not in (2, 4):
                raise ValueError("invalid pool request")
            count = int(fields[1])
            if not 2 <= count <= 1000000:
                raise ValueError("invalid pool length")
            data = source.read(4 * count)
            if len(data) != 4 * count:
                raise EOFError("short pool input")
            try:
                raw, value = scorer.pool(data)
                mos = pooled_mos(value, fields[2].decode("ascii"), int(fields[3])) if len(fields) == 4 else {}
                reply("VALUE", raw=raw, value=value, **mos, **scorer.memory())
            except Exception as exc:
                reply("ERROR", reason=failure(exc))
            finally:
                del data
            continue
        op, w, h = line.split()
        width, height = int(w), int(h)
        if op != b"RGB":
            raise ValueError("invalid input opcode")
        data = read_rgb(source, width, height)
        try:
            raw, value = scorer.score(data, width, height)
            reply("VALUE", raw=raw, value=value, **scorer.memory())
        except Exception as exc:
            reply("ERROR", reason=failure(exc))
        finally:
            del data


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__, profile=True))
