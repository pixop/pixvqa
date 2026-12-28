"""Streaming SimpleVQA on prepared SDR pictures, one timeline per visual side."""
from __future__ import annotations

from array import array
from collections import deque
import gc
import math
import os

from . import adapter

WINDOW = 32
BATCH = 8


class Timeline:
    """Retain one motion window, pending spatial transforms and FP32 logits."""

    def __init__(self, step, model, *, fixed=False):
        if not 1 <= step <= 125000:
            raise ValueError("invalid SimpleVQA step")
        if fixed and step != WINDOW:
            raise ValueError("fixed sampling requires a full motion window")
        self.fixed = fixed
        self.step = step
        self.model = model
        self.count = self.windows = 0
        self.spatial = deque()
        self.motion = deque(maxlen=WINDOW)
        self.batch = []
        self.logits = array("f")

    def push(self, index, image):
        if index != self.count:
            raise ValueError("SimpleVQA picture out of order")
        offset = index % self.step
        if not offset:
            self.spatial.append(self.model.spatial_transform(image))
        if offset < WINDOW:
            self.motion.append(self.model.motion_transform(image))
        self.count += 1
        # Below 32 fps the next spatial sample can arrive before this
        # window ends. Above 32 fps wait until the entire interval exists.
        if self.count == self.windows*self.step + max(WINDOW, self.step):
            self._window(list(self.motion))

    def _window(self, frames):
        if not 0 < len(frames) <= WINDOW:
            raise ValueError("invalid SimpleVQA window")
        frames.extend([frames[-1]] * (WINDOW - len(frames)))
        self.batch.append((self.spatial.popleft(), self.model.features(frames)))
        self.windows += 1
        # A local prediction must be reproducible when the buffer grows.
        # CUDA convolution kernels can change with the regression batch
        # size. Use one sample per call for fixed windows, even at 32 fps.
        if self.fixed or len(self.batch) == BATCH:
            self._regress()

    def _regress(self):
        if self.batch:
            self.logits.extend(self.model.regress(self.batch))
            self.batch.clear()

    def finish(self, count):
        n = count // self.step
        if self.count != count or n < (1 if self.fixed else 8):
            raise ValueError("insufficient SimpleVQA samples")
        while self.windows < n:
            # Final motion clips can overlap a partial spatial interval.
            # Use every real frame left in that clip, then repeat the last.
            remaining = count - self.windows*self.step
            if remaining >= WINDOW or remaining > len(self.motion):
                raise ValueError("missing SimpleVQA motion frames")
            self._window(list(self.motion)[-remaining:])
        self._regress()
        if len(self.logits) != n or not all(map(math.isfinite, self.logits)):
            raise ValueError("incomplete SimpleVQA regression")
        score = self.model.pool(self.logits)
        if not math.isfinite(score):
            raise ValueError("nonfinite SimpleVQA score")
        return score


def image_transforms():
    from torchvision import transforms

    spatial_transform = transforms.Compose([
        transforms.Resize(520), transforms.CenterCrop(448), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    motion_transform = transforms.Compose([
        transforms.Resize([224, 224]), transforms.ToTensor(),
        transforms.Normalize([.45]*3, [.225]*3),
    ])
    return spatial_transform, motion_transform


class Model:
    def __init__(self, repository, checkpoint, requested, threads):
        from pixvqa_device import resolve_frame_device
        from pixvqa_frame import FrameError, failure
        import torch

        torch.set_num_threads(threads or min(8, os.cpu_count() or 1))
        try:
            self.demo, self.motion, self.regressor = adapter.frame_models(repository, checkpoint)
        except adapter.FrameAssetError as exc:
            raise FrameError(exc.reason, str(exc)) from exc
        self.spatial_transform, self.motion_transform = image_transforms()
        selected = resolve_frame_device(requested, torch)
        self.fallback = "none"
        if selected == "cpu" and resolve_frame_device("auto", torch) == "cpu":
            self.fallback = "no-accelerator"
        try:
            self._probe(selected)
            return
        except Exception as exc:
            if requested != "auto" or selected == "cpu":
                raise
            self.fallback = failure(exc, "simplevqa")
        self.motion.cpu()
        self.regressor.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        self._probe("cpu")

    def _probe(self, device):
        import torch
        from PIL import Image

        self.device = torch.device(device)
        self.motion.to(self.device)
        self.regressor.to(self.device)
        image = Image.new("RGB", (32, 32))
        motion = self.features([self.motion_transform(image)] * WINDOW)
        value, = self.regress([(self.spatial_transform(image), motion)])
        if not math.isfinite(value):
            raise ValueError("SimpleVQA probe failed")

    def features(self, frames):
        import torch

        with torch.inference_mode():
            clip = torch.stack(frames).unsqueeze(0).permute(0, 2, 1, 3, 4)
            pathways = self.demo.pack_pathway_output(clip, self.device)
            slow, fast = self.motion(pathways)
            if slow.device.type != self.device.type or fast.device.type != self.device.type:
                raise RuntimeError("SlowFast output device mismatch")
            return torch.cat([slow.squeeze(), fast.squeeze()]).cpu()

    def regress(self, batch):
        import torch

        # The pinned forward regresses each sample independently, then
        # averages the logits. Capture them before that final mean to avoid
        # weighting a small last batch like a full one.
        with torch.inference_mode():
            x, features = zip(*batch)
            logits = []
            hook = self.regressor.quality.register_forward_hook(lambda _, __, out: logits.append(out))
            try:
                self.regressor(torch.stack(x)[None].to(self.device), torch.stack(features)[None].to(self.device))
            finally:
                hook.remove()
            tensor, = logits
            if tensor.device.type != self.device.type:
                raise RuntimeError("SimpleVQA output device mismatch")
            if tensor.shape != (len(batch), 1) or tensor.dtype != torch.float32:
                raise RuntimeError("unexpected SimpleVQA regression shape or precision")
            return tensor.flatten().cpu().tolist()

    def pool(self, logits):
        import torch

        with torch.inference_mode():
            values = torch.frombuffer(logits, dtype=torch.float32).view(1, -1).to(self.device)
            return torch.mean(values, dim=1).item()
