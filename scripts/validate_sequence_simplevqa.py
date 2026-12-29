#!/usr/bin/env python3
"""Compare streamed SDR SimpleVQA inputs and scores with the pinned file adapter.

Run in the configured learned environment. Only this test writes lossless
reference fixtures. Scoring a frame job never creates a video or calls FFmpeg.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
from frame_cvqa import Worker, check_device, reference_device
from frame_sequence import sequence
from pixvqa_simplevqa import adapter, PINNED_CHECKPOINT_SHA256, SLOWFAST_NAME, SLOWFAST_SHA256
from pixvqa_simplevqa.stream import Timeline, image_transforms

W, H = 320, 180


def picture(i, side):
    y, x = np.indices((H, W))
    r, g, b = (x + 2*i) % 256, (y + i) % 256, (2*x + y//5 + i) % 256
    rgb = np.stack((r, g, b), axis=2)
    if side == "right":
        rgb = rgb//22*22
        rgb[:, ::9] //= 2
    return rgb.astype("uint8")


class CheckInputs:
    """Check prepared tensors without keeping a second clip in memory."""

    def __init__(self, trace, demo):
        self.trace, self.demo = trace, demo
        self.spatial_transform, self.motion_transform = image_transforms()
        self.spatial = hashlib.sha256()
        self.index = 0

    def features(self, motion):
        batch = torch.stack(motion)[None].permute(0, 2, 1, 3, 4)
        slow, fast = self.demo.pack_pathway_output(batch, "cpu")
        for key, tensor in (("slow", slow), ("fast", fast)):
            digest = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
            assert self.trace[f"motion_{key}_{self.index}"] == digest, (self.index, key)
        self.index += 1

    def regress(self, batch):
        for spatial, _ in batch:
            self.spatial.update(spatial.contiguous().numpy().tobytes())
        return [0.] * len(batch)

    def pool(self, values):
        assert self.trace["spatial_input"] == self.spatial.hexdigest()
        assert len(values) == self.index
        return 0.


def reference(folder, args, count, side, demo):
    path = folder / f"metrics_{side}_sdr.avi"
    cmd = [args.encoder, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{W}x{H}", "-framerate", str(args.fps), "-i", "-", "-filter_threads", "2",
           "-c:v", "ffv1", "-threads", "2", "-pix_fmt", "bgr0", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(count):
            encoder.stdin.write(picture(i, side).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFV1 fixture encoding failed")

    with tempfile.TemporaryDirectory() as logs:
        os.environ["PIXVQA_SIMPLEVQA_TRACE_DIR"] = logs
        result = adapter.run(args.repo, args.checkpoint, path, device=args.reference_device)
        assert result["device"] == args.reference_device
        del os.environ["PIXVQA_SIMPLEVQA_TRACE_DIR"]
        records, = Path(logs).glob("*.jsonl")
        trace = {r["stage"]: r["sha256"] for r in map(json.loads, records.read_text().splitlines())}
    assert result["video_metadata"]["frame_count"] == count
    checker = CheckInputs(trace, demo)
    timeline = Timeline(args.fps, checker)
    for i in range(count):
        timeline.push(i, Image.fromarray(picture(i, side)))
    timeline.finish(count)
    print(f"{side} matched 448x448 spatial input and all {checker.index} SlowFast tensor pairs", flush=True)
    return result["quality_score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--encoder", default="ffmpeg")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--tail", type=int, default=0)
    parser.add_argument("--save-clips", type=Path)
    args = parser.parse_args()
    args.reference_device = reference_device(args.device)
    if args.samples < 8 or not 0 <= args.tail < args.fps:
        parser.error("use at least eight samples and fewer than one second of extra frames")
    if adapter.digest(args.checkpoint) != PINNED_CHECKPOINT_SHA256:
        parser.error("expected the pinned SimpleVQA checkpoint")
    if adapter.digest(Path(torch.hub.get_dir()) / "checkpoints" / SLOWFAST_NAME) != SLOWFAST_SHA256:
        parser.error("expected the pinned SlowFast backbone")
    demo = adapter.frame_demo(args.repo)
    count = args.fps*args.samples + args.tail
    sides = ("left", "right")
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.save_clips or Path(tmp)
        folder.mkdir(exist_ok=True, parents=True)
        expected = {side: reference(folder, args, count, side, demo) for side in sides}

    def source(i, side):
        return picture(i, side).tobytes()

    with Worker(args.config) as worker:
        for mode in ("buffer", "capture"):
            settings = dict(mode=mode, transfers=("bt709", "bt709"), device=args.device, depth=8,
                            metrics="simplevqa", fps=(args.fps, 1), qcs="off", simple_step="native")
            records = sequence(worker, W, H, 8*args.fps-1, source, **settings)
            assert all(r.get("reason") == "need-eight-spatial-samples" for r in records
                       if r["op"] in ("SKIP", "SUMMARY")) and records[-1]["status"] in ("partial", "unavailable")
            if mode == "capture":
                settings.update(metrics="psnr,xpsnr,simplevqa", qcs="on")
            r = sequence(worker, W, H, count, source, **settings)
            assert r[-1]["status"] == "ok", r[-6:]
            info, = (s for s in r if s["op"] == "MODEL")
            check_device(info, args.device)
            assert info["hash-checkpoint-sha256"] == PINNED_CHECKPOINT_SHA256 and info["hash-backbone-sha256"] == SLOWFAST_SHA256
            pooled = {s["side"]: s for s in r if s["op"] == "SUMMARY" and s["metric"] == "simplevqa"}
            assert set(pooled) == set(sides)
            for side, item in pooled.items():
                samples = [s for s in r if s["op"] == "SCORE" and s["metric"] == "simplevqa" and s["side"] == side]
                assert len(samples) == int(item["samples"]) == args.samples
                assert [int(s["index"]) for s in samples] == list(range(0, args.samples * args.fps, args.fps))
                assert item["qcs-reason"] == ("disabled" if mode == "buffer" else "none")
                score = float(item["value"])
                delta = abs(expected[side] - score)
                print(f"{args.device} {mode} {side} {args.samples} samples, {args.fps} fps, "
                      f"file ({args.reference_device}) {expected[side]:.9f}, worker {score:.9f}, delta {delta:.3g}, "
                      f"peak RSS {item['rss']}, peak allocated {item['allocated']}", flush=True)
                assert delta < 1e-5, (score, expected[side])
    print("PASS SimpleVQA stream parity")


if __name__ == "__main__":
    main()
