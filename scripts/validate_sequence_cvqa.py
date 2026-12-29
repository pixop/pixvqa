#!/usr/bin/env python3
"""Check HLG sequence scores against independent PQ and the PixVQA file adapter.

Run with the CVQA Python environment. See docs/FRAME_IPC.md. The optional
--save-clips generates matched, lossless player fixtures in a new directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from validate_frame_cvqa import ROOT, Worker, gamma, render, rgb8, synthetic
from frame_cvqa import check_device, reference_device
from frame_sequence import METRIC, qcs, sequence
from pixvqa_cvqahdr import adapter
from pixvqa_cvqahdr.mos_calibration import predict_sequence_mos


def encode(path, args, frames, trc, depth):
    raw, planar = ("rgb48le", "gbrp16le") if depth == 16 else ("rgb24", "bgr0")
    w, h = args.size
    command = [args.encoder, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", raw,
               "-video_size", f"{w}x{h}", "-framerate", f"{args.fps[0]}/{args.fps[1]}", "-i", "-",
               "-filter_threads", "4", "-c:v", "ffv1", "-threads", "4", "-pix_fmt", planar,
               "-vf", f"setparams=color_primaries=bt2020:color_trc={trc}",
               "-color_range", "pc", "-colorspace", "rgb", "-color_trc", trc,
               "-color_primaries", "bt2020", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for image in frames:
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFV1 fixture encoding failed")


def validate(args, folder):
    w, h = args.size
    base = synthetic(w, h)
    media = None
    if args.rgb48le:
        media = np.memmap(args.rgb48le, dtype="<u2", mode="r", shape=(args.frames, h, w, 3))
    fps = args.fps[0]/args.fps[1]
    plan = adapter.sampling_plan(args.frames, fps, args.interval)
    indices = [s["frame_index"] for s in adapter.sample_schedule(plan)]
    exponent = float(np.float32(float(gamma(args.peak))))
    level = f"1:100:{args.peak}:{exponent}"
    sides = ("left", "right")

    def picture(i, side, pq=False):
        image = np.roll(base, 3*i, axis=1) if media is None else media[i]
        # A controlled disturbance on just one side, including midpoints.
        if side == "right" and args.frames//3 <= i < 2*args.frames//3:
            image = image.copy()
            image[::4] = 0
        return render(image, args.peak, exponent) if pq else image

    if args.save_clips:
        args.save_clips.mkdir(parents=True, exist_ok=False)
        for side in sides:
            for name, tag in (("hlg", "arib-std-b67"), ("pq", "smpte2084")):
                frames = (picture(i, side, name == "pq") for i in range(args.frames))
                encode(args.save_clips / f"metrics_{side}_{name}.mkv", args, frames, tag, 16)

    conf = folder / "learned.toml"
    assets = dict(repository=str(args.repo), checkpoint=str(args.repo / "NR_HDR_VQA.pth"),
                  profile=str(args.repo / "NR_HDR_VQA.npy"))
    with conf.open("w", encoding="utf-8") as f:
        print("[learned]", file=f)
        print("adapter_path =", json.dumps(str(ROOT / "python"), ensure_ascii=False), file=f)
        print("[cvqa-hdr-nr]", file=f)
        for key, path in dict(python=sys.executable, **assets).items():
            print(key, "=", json.dumps(path, ensure_ascii=False), file=f)
    lower, upper = args.bounds
    report = dict(peak=args.peak, fps=args.fps, indices=indices, interval=plan["sample_interval_sec_effective"],
                  tail=plan["tail_frames"], range=args.bounds, device=args.device)
    with Worker(conf) as worker:
        for mode, pq in (("buffer", False), ("capture", False), ("capture", True)):
            trc = "pq" if pq else "hlg"
            records = sequence(worker, w, h, args.frames, lambda i, side: picture(i, side, pq).tobytes(),
                               mode=mode, fps=args.fps, interval=args.interval, device=args.device,
                               levels=(level, level), transfers=(trc, trc), threads=args.threads,
                               mos_heights=(h, h), ranges=f"{METRIC}:{lower}:{upper}")
            if records[-1]["status"] != "ok":
                raise RuntimeError(records[:3] + records[-3:])
            info, = (r for r in records if r["op"] == "MODEL" and r["metric"] == METRIC)
            check_device(info, args.device)
            for side in sides:
                samples = [r for r in records if r["op"] == "SCORE" and r["side"] == side]
                assert [int(r["index"]) for r in samples] == indices
                side_plan, = (r for r in records if r["op"] == "PLAN" and r["side"] == side)
                assert side_plan["effective"] == "pq"
                summary, = (r for r in records if r["op"] == "SUMMARY" and r["side"] == side)
                assert int(summary["samples"]) == len(indices) and summary["excluded"] == "0"
                trace = dict(raw=[float(r["raw"]) for r in samples],
                             scores=[float(r["value"]) for r in samples],
                             pooled=float(summary["value"]), raw_mean=float(summary["raw"]),
                             qcs=float(summary["qcs"]), worst=int(summary["worst-index"]))
                expected = predict_sequence_mos(trace["pooled"], transfer="pq", encoded_height=h)
                assert int(summary["mos-height"]) == h and summary["mos-reason"] == "none"
                assert float(summary["estimated-mos"]) == expected.estimate and summary["mos-method"] == expected.method
                assert summary["mos-version"] == expected.version
                trace.update(estimated_mos=expected.estimate, mos_method=expected.method, mos_version=expected.version)
                independent = qcs(trace["scores"], lower, upper)
                assert abs(independent - trace["qcs"]) < 1e-10
                assert indices[int(np.argmin(trace["scores"]))] == trace["worst"]
                if side in report:
                    assert trace == report[side], (mode, trc, side)
                report[side] = trace
    if args.file:
        import torch
        torch.set_num_threads(args.threads)
        os.environ["PIXVQA_CVQA_NR_SAMPLE_INTERVAL_SEC"] = str(args.interval)
        # One model example per forward, just like M. The file adapter
        # independently chooses the midpoint frames and pools them.
        os.environ["PIXVQA_CVQA_NR_CHUNK_SIZE_SEC"] = str(args.interval)
        report["file_device"] = reference_device(args.device)
        for side in sides:
            video = folder / f"{side}.mkv"
            frames = (rgb8(picture(i, side, True)) for i in range(args.frames))
            encode(video, args, frames, "smpte2084", 8)
            result = adapter.run(str(video), **assets, device=report["file_device"],
                                 output_json=str(folder / f"{side}.json"), verify_decoded_frames=True)
            assert result["device"] == report["file_device"]
            samples = result["temporal"]["samples"]
            assert result["temporal"]["qcs_eligible"] and [s["frame_index"] for s in samples] == indices
            raw = [s["raw_model_score"] for s in samples]
            values = [s["quality_score"] for s in samples]
            trace = report[side]
            errors = dict(raw=max(abs(a-b) for a, b in zip(raw, trace["raw"])),
                          calibrated=max(abs(a-b) for a, b in zip(values, trace["scores"])),
                          raw_mean=abs(result["raw_model_score"]-trace["raw_mean"]),
                          pooled=abs(result["quality_score"]-trace["pooled"]),
                          qcs=abs(qcs(values, lower, upper)-trace["qcs"]))
            if h in (1080, 2160):
                assert result["mos_calibration"]["status"] == "available", result["mos_calibration"].get("reason")
                errors["estimated_mos"] = abs(result["mos_calibrated_cvqa"] - trace["estimated_mos"])
            else:
                assert result["mos_calibration"]["status"] == "unavailable" and "mos_calibrated_cvqa" not in result
            assert errors["raw"] < 1e-5 and errors["raw_mean"] < 1e-5
            assert max(errors.values()) < 1e-4, errors
            trace["file_error"] = errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--size", type=int, nargs=2, default=(384, 216))
    parser.add_argument("--fps", type=int, nargs=2, default=(30, 1))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--bounds", type=float, nargs=2, default=(0, 10))
    parser.add_argument("--peak", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rgb48le", help="packed full-range BT.2020 HLG frames instead of generated frames")
    parser.add_argument("--file", action="store_true", help="also check the file adapter using pinned FFmpeg")
    parser.add_argument("--encoder", default="ffmpeg")
    parser.add_argument("--save-clips", type=Path)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(validate(args, Path(temp)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
