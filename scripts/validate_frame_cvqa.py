#!/usr/bin/env python3
"""Opt-in real CVQA-HDR-NR qualification, independent of the player/display.

Run in the configured CVQA environment. See docs/FRAME_IPC.md. Fixtures are
local, generated on demand, and never written to either checkout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
from frame_cvqa import METRIC, Worker, check_device, mock_config, reference_device  # noqa: E402
from hlg_reference import gamma  # noqa: E402


def render(rgb, peak, exponent):
    """Independent double-precision BT.2100 reference, with bounded row scratch."""
    a = 0.17883277
    b = 1 - 4*a
    c = 1 - a * math.log(12-b)
    result = np.empty_like(rgb)
    for start in range(0, len(rgb), 128):
        signal = rgb[start:start+128].astype(np.float64) / 65535
        scene = np.where(signal <= .5, signal**2/3, (np.exp((signal-c)/a)+b)/12)
        y = (scene[..., 0]*2627 + scene[..., 1]*6780 + scene[..., 2]*593)/10000
        # Apply the same luminance-dependent factor to all three components.
        factor = peak * np.power(y, exponent-1, out=np.zeros_like(y), where=y > 0)
        light = scene * factor[..., None]
        m = np.minimum(light/10000, 1)**(2610/16384)
        pq = ((3424 + 2413*32*m) / (4096 + 2392*32*m))**(2523/32)
        result[start:start+128] = np.floor(pq * 65535 + .5)
    return result


def rgb8(rgb):
    return np.floor(rgb.astype(np.float64) / 257 + .5).astype("u1")


def synthetic(w, h):
    # Gradients, sharp and textured saturated regions, neutrals and knee cases.
    y, x = np.indices((h, w))
    r = ((x * 1023 // (w - 1)) + (y//13 % 3)*153) % 1024
    g = (y * 1023 // (h - 1) + (x//7 % 2)*332) % 1024
    b = (np.sin(x/11 + y/4)*510 + 512).astype(int)
    image = np.stack((r, g, b), axis=-1)
    image[:h//5] = np.linspace(0, 1023, w, dtype=int)[None, :, None]
    image[-h//6:, :w//2] = [1023, 0, 0]
    image[-h//6:, w//2:] = [0, 512, 1023]
    return np.rint(image*65535.0/1023).astype("<u2")


def estimates(result):
    if result[-1]["status"] != "ok":
        raise RuntimeError(result)
    scores = {}
    for rec in result:
        if rec["op"] == "SCORE" and rec["metric"] == METRIC:
            assert not any("mos" in k for k in rec)
            scores[rec["side"]] = float(rec["raw"]), float(rec["value"])
    return scores


def check_input(rgb, pq, level, directory):
    h, w, _ = rgb.shape
    reference = rgb8(pq)
    with Worker(mock_config(directory)) as probe:
        # Exercise the independent render and the display light shared with PU21.
        for metrics in (METRIC, "pu21-psnr," + METRIC):
            estimates(probe.frame(w, h, rgb.tobytes(), pq.tobytes(), levels=(level, level), metrics=metrics))
    # This capture is from a test-only backend, before any resizing/model code.
    for index in range(4):
        path = directory / f"{index}.rgb"
        actual = np.fromfile(path, "u1").reshape(h, w, 3)
        path.unlink()
        error = np.abs(actual.astype("i2") - reference)
        if error.max() != 0:
            raise AssertionError(f"capture {index}: {np.count_nonzero(error)} RGB8 errors, max {error.max()}")
    return reference


def compare_file(frames, expected, args, folder, effective):
    """Compare exact RGB, normalized tensor, quality1 and official calibration."""
    from pixvqa_cvqahdr import adapter
    from pixvqa_video.ffmpeg_bgr import FFmpegCapture
    import torch

    torch.set_num_threads(args.threads)
    os.environ["PIXVQA_CVQA_NR_SAMPLE_INTERVAL_SEC"] = "1"
    os.environ["PIXVQA_CVQA_NR_CHUNK_SIZE_SEC"] = "1"
    h, w, _ = frames[0].shape
    video = str(folder / "pq.mkv")
    # Use a system encoder to make a lossless tagged RGB fixture. The adapter
    # itself uses PixVQA's pinned FFmpeg decoder. At 1 fps each frame is sampled.
    command = [args.encoder, "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{w}x{h}", "-framerate", "1", "-i", "-", "-c:v", "ffv1",
               "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084",
               "-pix_fmt", "bgr0", "-color_range", "pc", "-colorspace", "rgb", "-color_trc", "smpte2084",
               "-color_primaries", "bt2020", "-threads", "4", video]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image in frames:
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("could not encode lossless fixture")
    capture = FFmpegCapture(video)
    try:
        for image in frames:
            ok, bgr = capture.read()
            assert ok and np.array_equal(image, bgr[..., ::-1]), "decoder changed RGB codes"
    finally:
        capture.release()
    result = adapter.run(video, args.repo, args.checkpoint, args.profile, reference_device(args.device),
                         str(folder / "file.json"))
    assert result["device"] == reference_device(effective)
    samples = result["temporal"]["samples"]
    assert len(samples) == len(expected) and not result["temporal"]["padded_samples"]
    actual = [[r["raw_model_score"], r["quality_score"]] for r in samples]
    raw, calibrated = np.max(np.abs(np.array(expected) - actual), axis=0)
    # Independently use the pinned upstream VideoCapture/resize/normalize path.
    _, official = adapter.import_official(args.repo)
    original, _ = official.video_processing(video)
    transform = adapter.FrameTransform()
    tensor = max(float((transform(image) - original[i]).abs().max()) for i, image in enumerate(frames))
    assert tensor == 0 and raw < 1e-5 and calibrated < 1e-4, (tensor, raw, calibrated)
    return dict(device=result["device"], samples=len(expected), rgb8_max=0, tensor_max=tensor,
                raw_max=float(raw), calibrated_max=float(calibrated))


def validate(args, folder):
    w, h = args.size
    rgb = np.fromfile(args.rgb48le, "<u2").reshape(h, w, 3) if args.rgb48le else synthetic(w, h)
    hlg = rgb.tobytes()
    inputs, expected = [], []
    report = dict(size=[w, h], peaks=[])
    with Worker(args.config) as worker:
        start = time.monotonic()
        model = worker.preload(args.device, args.threads)
        report["cold_seconds"] = time.monotonic()-start
        if model["op"] != "MODEL":
            raise RuntimeError(model)
        check_device(model, args.device)
        report["model"] = model

        def run(a, b, transfers=("hlg", "pq"), **options):
            result = worker.frame(w, h, a, b, transfers, device=args.device, threads=args.threads, **options)
            info, = (r for r in result if r["op"] == "MODEL" and r["metric"] == METRIC)
            assert info["warm"] == "yes", info
            check_device(info, args.device)
            return estimates(result)

        for peak in (600, 1000, 4000):
            exponent = float(np.float32(float(gamma(peak))))
            level = f"1:100:{peak}:{exponent}"
            levels = (level, level)
            pq = render(rgb, peak, exponent)
            with tempfile.TemporaryDirectory() as temp:
                inputs.append(check_input(rgb, pq, level, Path(temp)))
            other = pq.tobytes()
            scores = run(hlg, other, levels=levels)
            assert scores["left"] == scores["right"], scores
            expected.append(scores["left"])
            report["peaks"].append(dict(peak=peak, gamma=exponent, raw=scores["left"][0],
                                        value=scores["left"][1], rgb8_mismatches=0,
                                        raw_delta=0, calibrated_delta=0))
            # Metadata for gain/SDR white is descriptive. These comparison
            # pixels have already had gain applied exactly once.
            assert run(hlg, other, levels=(level.replace("1:100:", "2:203:"), level)) == scores
            mixed = run(hlg, other, levels=levels, metrics="pu21-psnr," + METRIC)
            assert mixed == scores
            if peak == 1000:
                baseline = scores["left"]
                as_pq = run(hlg, other, ("pq", "pq"), levels=levels)["left"]
                report["bypass"] = as_pq[1]
                # An incorrect no-op conversion should also fail at pixel level.
                assert not np.array_equal(inputs[-1], rgb8(rgb))
                target = other
                target_levels = levels
        assert not all(np.array_equal(inputs[0], image) for image in inputs[1:])

        # Force two different, independently checked inputs through the same
        # model. Neither side is a reference for the other.
        degraded = rgb.copy()
        degraded[::5, :, :] = 0
        degraded = degraded.tobytes()
        pair = run(hlg, degraded, ("hlg", "hlg"), levels=target_levels)
        assert pair["left"] == baseline
        assert pair == run(hlg, degraded, ("hlg", "hlg"), levels=target_levels)
        assert run(degraded, hlg, ("hlg", "hlg"), levels=target_levels) == {
            "right": pair["left"], "left": pair["right"]}
        for side in ("left", "right"):
            assert run(hlg, degraded, ("hlg", "hlg"), levels=target_levels, sides=side) == {side: pair[side]}
        assert run(hlg, hlg, ("hlg", "hlg"), levels=target_levels) == dict(left=baseline, right=baseline)
        report["degraded"] = pair["right"][1]
        sdr = rgb8(rgb).tobytes()
        sdr8 = run(sdr, sdr, ("bt709", "bt709"), depth=8)
        sdr16 = run(hlg, hlg, ("bt709", "bt709"))
        assert sdr8["left"] == sdr8["right"] == sdr16["left"] == sdr16["right"]
        assert run(hlg, target, ("bt709", "pq")) == {"left": sdr8["left"], "right": baseline}
        report["sdr"] = sdr8["left"][1]
        if args.benchmark:
            for name, a, b, trc in (("pq", target, target, ("pq", "pq")),
                                    ("hlg", hlg, hlg, ("hlg", "hlg"))):
                elapsed = []
                for i in range(args.benchmark + 1):
                    start = time.monotonic()
                    result = run(a, b, trc, levels=target_levels)
                    if i:
                        elapsed.append((time.monotonic()-start)*1000)
                    assert result["left"] == result["right"] == baseline
                report[name+"_ms"] = dict(median=float(np.median(elapsed)), p95=float(np.percentile(elapsed, 95)),
                                          samples=args.benchmark)
    if args.file:
        report["file_adapter"] = compare_file(inputs, expected, args, folder, model["device"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Pinned CompressedVQA-HDR checkout")
    parser.add_argument("--checkpoint")
    parser.add_argument("--profile")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--file", action="store_true", help="Also compare the file adapter, needs pinned FFmpeg")
    parser.add_argument("--encoder", default="ffmpeg")
    parser.add_argument("--benchmark", type=int, default=0, help="Number of warm pairs per transfer")
    parser.add_argument("--rgb48le", help="One packed, full-range BT.2020 HLG picture")
    parser.add_argument("--size", type=int, nargs=2, default=(512, 288), metavar=("W", "H"))
    args = parser.parse_args()
    args.repo = os.path.abspath(args.repo)
    args.checkpoint = os.path.abspath(args.checkpoint or os.path.join(args.repo, "NR_HDR_VQA.pth"))
    args.profile = os.path.abspath(args.profile or os.path.join(args.repo, "NR_HDR_VQA.npy"))
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        args.config = folder / "learned.toml"
        with args.config.open("w", encoding="utf-8") as f:
            print("[learned]", file=f)
            print("adapter_path =", json.dumps(str(ROOT / "python"), ensure_ascii=False), file=f)
            print("[cvqa-hdr-nr]", file=f)
            for key, path in (("python", sys.executable), ("repository", args.repo),
                              ("checkpoint", args.checkpoint), ("profile", args.profile)):
                print(key, "=", json.dumps(path, ensure_ascii=False), file=f)
        print(json.dumps(validate(args, folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
