"""Streaming HDR-ChipQA using the pinned extractor's spatial and temporal kernels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pixvqa_hdr_chipqa import FEATURE_DIM


def temporal(module, history):
    """One non-overlapping five-frame gradient window at one scale."""
    # The reference stores normalized gradients in float64 before filtering.
    block = np.asarray(history, dtype=np.float64)
    _, height, width = block.shape
    time = np.arange(5, dtype=np.float64)
    window = (time * (1 - time / 2) * np.exp(-time))[::-1]
    filtered = module.spatiotemporal_mscn(block, window)
    angles = np.arange(0, np.pi, np.pi / 6)
    offsets = np.arange(-2, 3)[:, None]
    dy = np.rint(offsets * np.sin(angles)).astype(np.int32)
    dx = np.rint(offsets * np.cos(angles)).astype(np.int32)
    rows, cols = np.mgrid[5:height-20:20, 5:width-20:20]
    chips = module.find_kurtosis_sts(filtered, 5, rows.ravel(), cols.ravel(), dy, dx, angles)
    plane = module.unblockshaped(np.reshape(chips, (-1, 5, 5)), 5 * rows.shape[0], 5 * rows.shape[1])
    return module.ChipQA.save_stats.extract_subband_feats(plane)


class Stream:
    """One side of one job. Parallel work never spans a frame boundary."""

    def __init__(self, module, width, height, depth, color, threads):
        if (color not in ("BT709", "BT2020") or depth not in (8, 10) or not 1 <= threads <= 256
                or min(width, height) < 52 or (width | height) % 2 or width * height > 4096 * 2160):
            raise ValueError("invalid input format")
        self.module = module
        self.stats = module.ChipQA.save_stats
        self.width, self.height, self.depth = width, height, depth
        self.weights = [.2627, .0593] if color == "BT2020" else [.2126, .0722]
        self.size = width * height * 3
        self.offset = 4 if depth == 10 else 1
        self.spatial, self.deviations, self.chips = [], [], []
        self.gradients = ([], [])
        self.pool = ThreadPoolExecutor(min(threads, 8)) if threads > 1 else None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def gradient(self, y):
        dx = cv2.Sobel(y, -1, 1, 0)
        dy = cv2.Sobel(y, -1, 0, 1)
        return self.stats.compute_image_mscn_transform(np.sqrt(dx**2 + dy**2), self.offset)[0]

    def channel(self, task):
        image, offset, nonlinear = task
        if nonlinear:
            image = self.module.Y_compute_lnl(image)[:, :, 0]
        normalized = self.stats.compute_image_mscn_transform(image, offset)[0]
        return self.stats.extract_subband_feats(normalized)

    def channels(self, scale):
        return cv2.split(self.module.colour_utils.YCbCr_to_RGB(scale, K=self.weights))

    def extract(self, data):
        if len(data) != self.size or len(self.spatial) >= 1000000:
            raise ValueError("wrong HDR-ChipQA frame size or count")
        # Native uint16 planes hold limited 8- or 10-bit codes.
        pixels = self.width * self.height
        codes = np.frombuffer(data, np.uint16)
        y = codes[:pixels].reshape(self.height, self.width).astype(np.float32)
        uv = codes[pixels:].reshape(2, self.height // 2, self.width // 2).repeat(2, 1).repeat(2, 2)
        yuv = np.stack((y, uv[0], uv[1]), axis=2) / ((1 << self.depth) - 1)
        half = (self.width // 2, self.height // 2)
        luma = (y, cv2.resize(y, half, interpolation=cv2.INTER_LANCZOS4))

        # Overlap RGB conversion with luma and gradient work. Ordered map
        # preserves adjacent full/half scales in the regression vector.
        apply = self.pool.map if self.pool else map
        rgb = apply(self.channels, (yuv, cv2.resize(yuv, half, interpolation=cv2.INTER_LANCZOS4)))
        luminance = apply(self.channel, [(plane, .001 if nl else self.offset, nl)
                                         for nl in (False, True) for plane in luma])
        gradients = apply(self.gradient, luma)
        planes = list(rgb)
        # The nonlinear filter has depth one, so each RGB channel is independent.
        color = apply(self.channel, [(scale[c], .001, nl)
                                     for nl in (False, True) for c in range(3) for scale in planes])
        for history, gradient in zip(self.gradients, gradients):
            history.append(gradient)
        return np.concatenate([*luminance, *color])

    def append(self, data):
        self.spatial.append(self.extract(data))
        if len(self.spatial) % 5 == 0:
            self.deviations.append(np.std(self.spatial[-5:], axis=0))
            self.chips.append(np.concatenate([temporal(self.module, g) for g in self.gradients]))
            for history in self.gradients:
                history.clear()

    def finish(self, count):
        if count < 5 or count != len(self.spatial):
            raise ValueError("incomplete HDR-ChipQA sequence")
        # Include the partial tail only in the spatial mean. Preserve the
        # upstream reduction order even when the thread count changes.
        vector = np.concatenate([np.average(group, axis=0) for group in
                                 (self.spatial, self.deviations, self.chips)])
        if vector.shape != (FEATURE_DIM,) or not np.isfinite(vector).all():
            raise ValueError("invalid HDR-ChipQA features")
        return vector
