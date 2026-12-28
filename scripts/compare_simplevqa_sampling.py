#!/usr/bin/env python3
"""Compare native and fixed SimpleVQA on local CFR, limited-range BT.709 clips.

Run from a source checkout with PIXVQA_BIN set. Each line of stdout is a
JSON result for one input. Decode the same RGB24 pictures for each pass.
No temporary media, Python ML packages or GPU are required by the driver.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from frame_cvqa import Worker, check_device
from frame_sequence import qcs, sequence


def probe(path, args):
    fields = "width,height,avg_frame_rate,r_frame_rate,nb_frames,color_transfer,color_range,color_space"
    cmd = [args.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=" + fields, "-of", "json", str(path)]
    stream, = json.loads(subprocess.check_output(cmd))["streams"]
    for field, value in (("color_transfer", "bt709"), ("color_space", "bt709"), ("color_range", "tv")):
        if stream.get(field) != value:
            raise ValueError(f"{path.name} requires {field}={value}")
    rate = Fraction(stream["avg_frame_rate"])
    if round(rate) <= 0 or rate != Fraction(stream["r_frame_rate"]) or not stream.get("nb_frames"):
        raise ValueError(f"{path.name} requires a constant frame rate and frame count")
    return stream["width"], stream["height"], rate, int(stream["nb_frames"])


def measure(worker, path, args, size, rate, count, sampling, mode):
    width, height = size
    step = 32 if sampling == "32" else round(rate)
    # Match video-compare's default (quality) RGB24 converter, including
    # full horizontal chroma interpolation for subsampled YUV inputs.
    cmd = [args.ffmpeg, "-nostdin", "-v", "error", "-threads", "3", "-i", str(path),
           "-map", "0:v:0", "-an", "-frames:v", str(count), "-filter_threads", "3",
           "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+full_chroma_int+accurate_rnd",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    digest = hashlib.sha256()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        def source(index, side):
            data = decoder.stdout.read(width*height*3)
            if len(data) != width*height*3:
                raise RuntimeError(f"short decode at picture {index}")
            digest.update(data)
            return data

        try:
            records = sequence(worker, width, height, count, source, mode=mode,
                               fps=(rate.numerator, rate.denominator), depth=8,
                               metrics="simplevqa", simple_step=sampling, sides="right",
                               transfers=("bt709", "bt709"), device=args.device)
            if records[-1]["status"] != "ok":
                raise RuntimeError(records[-4:])
            if decoder.stdout.read(1) or decoder.wait():
                raise RuntimeError("incorrect decode length or failed decoder")
        finally:
            if decoder.poll() is None:
                decoder.kill()

    loaded, = (r for r in records if r["op"] == "LOADED")
    check_device(loaded, args.device)
    accepted, = (r for r in records if r["op"] == "ACCEPT")
    if int(accepted["simple-step"]) != step:
        raise ValueError(f"{path.name} worker accepted an unexpected SimpleVQA step")
    summary, = (r for r in records if r["op"] == "SUMMARY")
    predictions = [r for r in records if r["op"] == "SCORE"]
    indices = [int(r["index"]) for r in predictions]
    values = [float(r["value"]) for r in predictions]
    if indices != list(range(0, count//step*step, step)) or int(summary["samples"]) != len(values):
        raise ValueError("invalid SimpleVQA window schedule")
    score = float(summary["value"])
    if not math.isclose(score, math.fsum(values)/len(values), abs_tol=2e-6):
        raise ValueError("wrong SimpleVQA FP32 mean")
    if float(summary["minimum"]) != min(values) or int(summary["worst-index"]) != indices[values.index(min(values))]:
        raise ValueError("wrong SimpleVQA minimum")
    consistency = None
    if len(values) >= 2:
        consistency = float(summary["qcs"])
        if not math.isclose(consistency, qcs(values, 1, 5), rel_tol=0, abs_tol=1e-9):
            raise ValueError("SimpleVQA QCS differs from the empirical survival integral")
    elif summary["qcs"] != "none" or summary["qcs-reason"] != "need-two-samples":
        raise ValueError("unexpected single-window QCS")
    return dict(device=loaded["device"], checkpoint=loaded["checkpoint"], rgb_sha256=digest.hexdigest(),
                mode=mode, step=step, frames=count, score=score, qcs=consistency, values=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--short", action="store_true", help="also measure independent 32 and 64 frame prefixes")
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    with Worker(args.config.resolve()) as worker:
        for clip in args.clips:
            path = clip.resolve(strict=True)
            w, h, rate, count = probe(path, args)
            if count < max(32, 8*round(rate)) or count > 1000000:
                parser.error(f"{clip} must contain eight native intervals and fit in one job")

            def run(step, mode, n=count):
                return measure(worker, path, args, (w, h), rate, n, step, mode)

            native = run("native", "capture")
            fixed = run("32", "buffer")
            for key in ("device", "checkpoint", "rgb_sha256"):
                if native[key] != fixed[key]:
                    raise ValueError(f"different {key} between passes")
            row = dict(clip=path.name, rate=str(rate), native=native, fixed=fixed,
                       delta=fixed["score"]-native["score"])
            if args.short:
                for n in (32, 64):
                    if n <= count:
                        prefix = run("32", "capture" if n == 32 else "buffer", n)
                        if prefix["values"] != fixed["values"][:n//32]:
                            raise ValueError(f"{path.name} window scores changed with buffer length")
                        row[str(n)] = prefix
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
