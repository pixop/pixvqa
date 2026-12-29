#!/usr/bin/env python3
"""Check all HDR-ChipQA features and scores, then time cold and warm FIPC jobs.

Run with the feature interpreter. Pass --inputs HLG PQ to benchmark a pair of
tagged videos. Input decoding and reference computation are outside the timer.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
from frame_cvqa import Worker
from frame_sequence import sequence
from pixvqa_hdr_chipqa.frame_ipc import load
from pixvqa_hdr_chipqa.inference import features_to_npy
from pixvqa_hdr_chipqa.upstream_env import child_runner_script
from validate_sequence_vmaf import picture, planes


def reference(folder, module, settings, images, trc, threads):
    from pixvqa_hdr_chipqa.stream import Stream

    repo, python, inference = settings
    count, h, w, _ = images.shape
    color = "BT709" if trc == "bt709" else "BT2020"
    bits = 8 if images.itemsize == 1 else 10
    raw, features, array = (folder / name for name in ("input.yuv", "features.z", "features.npy"))
    stream = Stream(module, w, h, bits, color, threads)
    try:
        with raw.open("wb") as file:
            for image in images:
                yuv = planes(image, color == "BT2020")
                for plane in yuv:
                    plane.tofile(file)
                stream.append(b"".join(p.astype(np.uint16, copy=False).tobytes() for p in yuv))
        actual = stream.finish(count)
    finally:
        stream.close()

    # Run the checkout's own CLI and file reader in a fresh interpreter.
    # Only the legacy NumPy aliases and nested ChipQA import path are fixed.
    env = dict(os.environ, TMPDIR=str(folder), PIXVQA_HDR_CHIPQA_REPO=str(repo), PYTHONPATH=str(ROOT / "python"))
    runner = folder / "reference.py"
    runner.write_text(child_runner_script())
    subprocess.run([python, "-B", runner, "--input_file", raw, "--results_file", features,
                    "--width", str(w), "--height", str(h), "--bit_depth", str(bits), "--color_space", color],
                   env=env, check=True)
    features_to_npy(features, array, str(python))
    expected = np.load(array, allow_pickle=False)
    np.testing.assert_array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()
    # The two interpreters can use different joblib formats. Repack the
    # identical array, then read testing.py's score before NumPy rounds
    # it for the console. No PixVQA prediction code runs in this process.
    predict = """
import joblib, numpy as np, runpy, sys
features = np.load(sys.argv.pop(), allow_pickle=False)
joblib.dump({"features": features}, sys.argv[1])
result = runpy.run_path("testing.py", run_name="__main__")
print(float(result["score"][0]))
"""
    output = subprocess.check_output([inference, "-I", "-B", "-c", predict, folder / "model.z", array], cwd=repo)
    score = float(output.splitlines()[-1])
    digest = hashlib.sha256(expected.tobytes()).hexdigest()[:12]
    print(f"PASS {trc} {bits}-bit {w}x{h} {count} frames, 612 identical features "
          f"({digest}), score {score!r}", flush=True)
    return score


def check(args, module, settings, pair, transfers):
    n, h, w, _ = pair[0].shape
    depth = 8 * pair[0].itemsize
    expected = {}
    if not args.benchmark_only:
        for i, side in enumerate(("left", "right")):
            if args.sides in (side, "both"):
                with tempfile.TemporaryDirectory() as temp:
                    budget = max(1, (args.threads or 8) // (2 if args.sides == "both" else 1))
                    expected[side] = reference(Path(temp), module, settings, pair[i], transfers[i], budget)
    with Worker(args.config) as worker:
        for i in range(args.runs):
            mode = "capture" if i % 2 else "buffer"
            start = time.perf_counter()
            records = sequence(worker, w, h, n, lambda j, side: memoryview(pair[side == "right"][j]).cast("B"),
                               mode=mode, transfers=transfers, depth=depth, threads=args.threads,
                               sides=args.sides, metrics="hdr-chipqa")
            elapsed = time.perf_counter() - start
            assert records[-1]["status"] == "ok", records
            info, = (r for r in records if r["op"] == "MODEL")
            pooled = [r for r in records if r["op"] == "SUMMARY"]
            assert [r["side"] for r in pooled] == (["left", "right"] if args.sides == "both" else [args.sides])
            assert int(records[-1]["count"]) == n
            assert all(r["samples"] == "0" and r["reason"] == "none" for r in pooled)
            values = {r["side"]: float(r["value"]) for r in pooled}
            if not args.benchmark_only:
                assert info["warm"] == ("yes" if i else "no"), info
            if i == 0 and args.benchmark_only:
                expected = values
            assert values == expected, (values, expected)
            print(f"PASS {w}x{h} {mode} {n} pairs, warm={info['warm']} {elapsed:.3f}s {values}", flush=True)


def decode(path, width, height, count):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "3", "-i", path, "-vf",
                                    f"scale={width}:{height}", "-frames:v", str(count), "-threads", "2",
                                    "-pix_fmt", "rgb48le", "-f", "rawvideo", "-"])
    return np.frombuffer(data, "<u2").reshape(count, height, width, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=os.getenv("PIXVQA_LEARNED_CONFIG", ROOT / "config/learned_metrics.local.toml"))
    parser.add_argument("--inputs", type=Path, nargs=2, metavar=("HLG", "PQ"))
    parser.add_argument("--height", type=int, default=540, help="16:9 test height for --inputs")
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--sides", choices=("left", "right", "both"), default="both")
    parser.add_argument("--benchmark-only", action="store_true", help="time repeated jobs without computing references")
    args = parser.parse_args()
    if args.frames < 5 or args.runs < 1 or not 0 <= args.threads <= 256:
        parser.error("use at least five frames, at least one run and 0 to 256 threads")
    args.config = args.config.absolute()
    config = tomllib.loads(args.config.read_text())["hdr-chipqa"]
    settings = [args.config.parent / config[key] for key in ("repository", "feature_python", "inference_python")]
    module = None
    if not args.benchmark_only:
        module = load(settings[0].resolve())
        subprocess.run(["git", "-C", settings[0], "diff", "--exit-code", "HEAD", "--", "testing.py"], check=True)
    if args.inputs:
        w, h = args.height * 16 // 9, args.height
        if h < 52 or w * h > 4096 * 2160 or (w | h) % 2:
            parser.error("choose an even 16:9 size between 52 pixels high and 2160p")
        pair = [decode(path, w, h, args.frames) for path in args.inputs]
        check(args, module, settings, pair, ("hlg", "pq"))
    else:
        for depth, trc in ((8, ("bt709", "bt709")), (16, ("hlg", "pq"))):
            pair = [np.stack([picture(i, side, depth)[:108, :192] for i in range(args.frames)])
                    for side in ("left", "right")]
            check(args, module, settings, pair, trc)


if __name__ == "__main__":
    main()
