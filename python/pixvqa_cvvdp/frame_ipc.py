"""ColorVideoVDP on comparison RGB. Only the temporal filter and features survive each pair."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import threading

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_cvvdp import DISPLAY_MODELS, PINNED_COMMIT, PINNED_VERSION
from pixvqa_frame import failure, memory, model_binding, model_commands, run


class Pair:
    """One block of a video_source. Replicate padding needs only past frames."""

    def __init__(self, metric, rgb, index):
        self.rgb = rgb
        self.index = index
        self.display = metric.display_photometry

    def get_batch_size(self):
        return 1

    def get_video_size(self):
        # The pinned block reader only distinguishes a still from a video.
        # A capture has no final frame count until END.
        return (*self.rgb.shape[1:3], max(2, self.index + 1))

    def _frame(self, side, index, device, colorspace):
        from pycvvdp.video_source import numpy2torch_frame

        if index != self.index:
            raise ValueError("unexpected temporal read")
        frame = numpy2torch_frame(self.rgb[side], 0, device)
        return self.display.source_2_target_colorspace(frame, colorspace)

    def get_reference_frame(self, frame, device, colorspace):
        return self._frame(0, frame, device, colorspace)

    def get_test_frame(self, frame, device, colorspace):
        return self._frame(1, frame, device, colorspace)


class Stream:
    def __init__(self, metric, width, height, depth, fps):
        from pycvvdp.cvvdp_metric import cvvdp_frame_buffers

        if depth not in (8, 16) or min(width, height) < 16 or max(width, height) > 8192 or width * height > 4096 * 2160:
            raise ValueError("invalid input format")
        self.metric = metric
        self.width, self.height, self.depth, self.fps = width, height, depth, fps
        self.size = width * height * 6 * (depth // 8)
        self.history = cvvdp_frame_buffers()
        self.blocks = []
        self.pending = None
        self.count = 0

    def _video(self, rgb):
        # Keep the upstream filter state across calls, even when the final
        # count is unknown. Use its one-frame CPU block size on all devices.
        from pycvvdp.lpyr_dec import log_contrast_pyr, weber_contrast_pyr

        m = self.metric
        if not self.blocks:
            if m.temp_resample or not 0 < self.fps <= 1000:
                raise ValueError("unsupported frame rate")
            pyramid = log_contrast_pyr if m.contrast.startswith("log") else weber_contrast_pyr
            m.lpyr = pyramid(self.width, self.height, m.pix_per_deg, m.device, contrast=m.contrast)
            m.F, _ = m.get_temporal_filters(self.fps)
            m.filter_len = m.F[0].numel()
            # Bound the two 3-channel float histories even for extreme
            # input rates. A 2160p120 pair needs about 5.75 GiB.
            if self.width * self.height * m.filter_len * 6 * 4 > 8 * 1024**3:
                raise MemoryError("ColorVideoVDP filter history exceeds 8 GiB")
        index = len(self.blocks)
        source = Pair(m, rgb, index)
        color = "logLMS_DKLd65" if m.contrast == "log" else "DKLd65"
        block = m.read_block_of_frames(source, 4, self.history, 1, color, index, 1)
        features, _ = m.process_block_of_frames(block, source.get_video_size(), 2, m.lpyr, False)
        if features.device.type != m.device.type:
            raise RuntimeError("ColorVideoVDP feature device mismatch")
        self.blocks.append(features.detach().cpu())

    def append(self, data):
        import numpy as np
        import torch

        if len(data) != self.size or self.count >= 1000000:
            raise ValueError("wrong pair size or count")
        rgb = np.frombuffer(data, dtype="<u2" if self.depth == 16 else "u1").reshape(2, self.height, self.width, 3)
        with torch.no_grad():
            # A single pair uses the official image path, including image_int.
            if not self.count:
                self.pending = rgb
            else:
                if self.pending is not None:
                    self._video(self.pending)
                    self.pending = None
                self._video(rgb)
            self.count += 1

    def finish(self, count):
        import torch
        from pixvqa_cvvdp.temporal import channel_pooled_distortion

        if not count or count != self.count:
            raise ValueError("incomplete sequence")
        m = self.metric
        with torch.no_grad():
            if count == 1:
                result, _ = m.predict(self.pending[1], self.pending[0], dim_order="HWC", frames_per_second=0)
                return result.item(), [result.item()]
            features = torch.cat(self.blocks, dim=2).to(m.device)
            pooled = m.do_pooling_and_jods(features).item()
            q = channel_pooled_distortion(m, features, torch)
            check = m.met2jod(m.lp_norm(q, m.beta_t, dim=2, normalize=True).squeeze()).item()
            if pooled != check:
                raise ValueError("inconsistent temporal pool")
            return pooled, m.met2jod(q.reshape(-1)).tolist()


def set_threads(threads):
    import torch

    torch.set_num_threads(threads or min(os.cpu_count() or 1, 4))


def load(requested, threads):
    from pixvqa_cvvdp.adapter import runtime_metadata
    from pixvqa_device import resolve_frame_device
    import pycvvdp
    import torch

    # Release installs use an archive and record the revision beside the
    # interpreter. Direct VCS installations provide it in direct_url.json.
    package = runtime_metadata()["cvvdp"]
    stamp = Path(sys.prefix) / "COLORVIDEOVDP_COMMIT"
    revision = package["actual_commit"] or (stamp.read_text().strip() if stamp.is_file() else "")
    if package["version"] != PINNED_VERSION or revision != PINNED_COMMIT:
        raise RuntimeError("ColorVideoVDP version or revision does not match PixVQA")
    set_threads(threads)
    selected = resolve_frame_device(requested, torch)
    fallback = "none"

    def probe(name):
        device = torch.device(name)
        metric = pycvvdp.cvvdp(display_name="standard_fhd", device=device, temp_padding="replicate", quiet=True)
        s = Stream(metric, 64, 64, 8, 30)
        for _ in range(2):
            s.append(bytes(s.size))
        if s.finish(2)[0] != 10:
            raise ValueError("unexpected identity score")
        return device

    try:
        device = probe(selected)
    except Exception as exc:
        if requested != "auto" or selected != "cuda":
            raise
        fallback = failure(exc, "cvvdp")
        device = probe("cpu")
    return device, fallback


def serve(args, source, reply):
    try:
        # Even a disabled progress bar allocates a multiprocessing semaphore
        # on the image path. This private adapter only needs a thread lock.
        from tqdm import tqdm
        tqdm.set_lock(threading.RLock())

        device, fallback = load(args.device, args.threads)
        import pycvvdp
    except Exception as exc:
        reply("ERROR", reason=failure(exc, "cvvdp"))
        return 1
    reply("LOADED", threads="adjustable", **model_binding(args.device, device, fallback), revision=PINNED_COMMIT, **memory(device))
    stream = metric = None
    display = None
    for line in model_commands(source, reply, set_threads):
        try:
            op, *fields = line.decode("ascii").split()
            if op == "RESET":
                stream = None
            elif op == "START":
                name, w, h, depth, num, den = fields
                if name not in DISPLAY_MODELS:
                    raise ValueError("invalid display")
                if display != name:
                    metric = pycvvdp.cvvdp(display_name=name, device=device, temp_padding="replicate", quiet=True)
                    display = name
                stream = Stream(metric, int(w), int(h), int(depth), int(num) / int(den))
            elif op == "PAIR" and stream is not None:
                stream.append(source.read(stream.size))
            elif op == "FINISH" and stream is not None:
                count = int(fields[0])
                value, trace = stream.finish(count)
                stream = None
                if len(trace) != count or not math.isfinite(value) or not all(map(math.isfinite, trace)):
                    raise ValueError("invalid JOD trace")
                for i in range(0, count, 64):
                    reply("LOGITS", offset=i, values=",".join(map(str, trace[i:i+64])))
                reply("VALUE", value=value, **memory(device))
                continue
            else:
                raise ValueError("unexpected command")
            reply("OK")
        except Exception as exc:
            stream = None
            reply("ERROR", reason=failure(exc, "cvvdp"))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__, assets=()))
