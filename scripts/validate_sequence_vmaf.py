#!/usr/bin/env python3
"""Qualify FIPC/3.5 on identical YUV against PixVQA and its pinned libvmaf CLI.

Requires NumPy and a CPU build with the pinned HDR dependencies. When
PIXVQA_BIN points at the worker-only package, set PIXVQA_FILE_BIN to a full
PixVQA CLI with libvmaf. Use --uhd to
include all four 2160p auto models and --distances for the eight alternates.
Synthetic RGB tiles keep memory bounded.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from frame_cvqa import BIN, Worker
from frame_sequence import qcs, sequence

COLOR = "limited:bt2020:pq:bt2020nc"
CLI = os.environ.get("VMAF_CLI", str(ROOT / "deps/libvmaf-74f930d/bin/vmaf"))


def render(rgb, peak=1000, gamma=1.2, *, continuity=False):
    """Independent BT.2100 inverse HLG OETF, luminance-coupled OOTF and PQ."""
    a = .17883277
    b = 1 - 4*a
    # Use the same white-point anchor as PixVQA for the bit-exact YUV oracle.
    # Also test the independent continuity anchor from tests/hlg_reference.py.
    c = .5 - a*math.log(4*a) if continuity else 1 - a*math.log(12-b)
    signal = rgb / 65535.
    scene = np.where(signal <= .5, signal**2/3, (np.exp((signal-c)/a) + b)/12)
    scene[signal == 1] = 1
    y = scene @ np.array([.2627, .6780, .0593])
    light = scene * (peak * y**(gamma-1))[..., None]
    l = (light.clip(0, 10000)/10000)**(2610/16384)
    signal = ((3424/4096 + (2413/128)*l) / (1 + (2392/128)*l))**(2523/32)
    return np.floor(65535*signal + .5).astype("<u2")


def planes(rgb, hdr):
    """Full-range nonlinear RGB -> centered, limited-range 4:2:0."""
    h, w, _ = rgb.shape
    scale = 1 if rgb.itemsize == 1 else 4
    dtype = "uint8" if scale == 1 else "<u2"
    kr, kb = (2627, 593) if hdr else (2126, 722)
    peak = np.iinfo(rgb.dtype).max
    r, g, b = rgb.astype(np.int64).transpose(2, 0, 1)
    luma = kr*r + (10000-kr-kb)*g + kb*b
    y = 16*scale + (219*scale*luma + 5000*peak)//(10000*peak)

    def chroma(channel, k):
        total = (10000*channel-luma).reshape(h//2, 2, w//2, 2).sum((1, 3))
        divisor = 4*peak*(10000-k)
        return 128*scale + np.sign(total)*((112*scale*abs(total)+divisor//2)//divisor)

    return [p.astype(dtype) for p in (y, chroma(b, kb), chroma(r, kr))]


def picture(index, side, depth):
    # Moving edges, a gradient, saturated highlights and varying compression
    # artifacts. Individual components within a 2x2 cell deliberately differ.
    y, x = np.indices((216, 320))
    band = (x + 7*index + 2*y) % 320
    a = np.stack((band*203, (y*303+index*1237) % 65536, 65535-band*193), -1)
    a[(band > 70) & (band < 139) & (y < 102)] = (64000, 38000, 700)
    a[(band < 3) | (y > 210)] = 0
    if side == "right":
        step = (1031, 4357, 6789, 2159, 3217)[index % 5]
        a = (a//step)*step
        if index % 4 == 2:
            a = np.roll(a, 2, axis=1)
    return (a//257).astype("uint8") if depth == 8 else a.astype("<u2")


def standalone(directory, model, width, height, depth, fps, hdr, paths, count, automatic):
    w, h = str(width), str(height)
    ref, dist = map(str, paths)
    sides = []
    if hdr:
        for side in ("ref", "dist"):
            for name, value in zip(("range", "primaries", "trc", "matrix"), COLOR.split(":")):
                sides += [f"--color_{name}_{side}", value]
    log = directory / "vmaf.json"
    subprocess.run([CLI, "-r", ref, "-d", dist, "-w", w, "-h", h, "-p", "420", "-b", str(depth),
                    *sides, "--model", f"path={model}", "--json", "-o", str(log),
                    "--threads", "4", "--quiet"], check=True)
    lib = json.loads(log.read_text())
    reference = [f["metrics"]["vmaf"] for f in lib["frames"]]
    pooled = lib["pooled_metrics"]["vmaf"]["mean"]
    fmt = ["-s", f"{w}x{h}", "-f", f"420p:{depth}"]
    # A packaged frame-only binary needs a separate file CLI as its reference.
    pix = subprocess.run([os.environ.get("PIXVQA_FILE_BIN", str(BIN)), "--metrics", "vmaf", "--model", "auto" if automatic else str(model), "--device", "cpu",
                          "--hdr-transfer", "pq" if hdr else "sdr", "--qcs", "--threads", "4",
                          "--fps", f"{fps[0]}/{fps[1]}", "-r", ref, *fmt, "-t", dist, *fmt],
                         capture_output=True, text=True, env={**os.environ, "PIXVQA_QCS_TRACE": "1"})
    assert not pix.returncode and model.name in pix.stderr, pix.stderr
    trace = [float(s) for s in re.findall(r"qcs_sample vmaf (\S+)", pix.stderr)]
    mean = float(re.search(r"\[ VMAF mean:(\S+)", pix.stdout)[1])
    area = float(re.search(r"\[ VMAF-QCS value:(\S+)", pix.stdout)[1])
    assert len(reference) == len(trace) == count
    np.testing.assert_allclose(reference + [pooled], trace + [mean], atol=1e-5, rtol=0)
    return trace, mean, area, reference, pooled


def check(worker, directory, height, fps, depth, hdr, count, peak, distance=None):
    width = height*16//9
    factor = height//216, width//320
    hfr = fps[0] > 30*fps[1]
    family = ("hdr_vmaf_v1.1.8" if hdr else "vmaf_v1.0.16") + ("_hfr" if hfr else "")
    if height == 1080:
        stem = family + ("_5d0h" if distance == "5h" else "_3d0h")
    else:
        stem = family + ("_3d0h_2160" if distance == "3h" else "_1d5h_2160")
    model = ROOT / "model" / (family if hdr else "") / (stem + ".json")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    gamma = 1.2 + .42*math.log10(peak/1000)
    levels = f"1:100:{peak}:{gamma}"
    paths = [directory / "ref.yuv", directory / "dist.yuv"]
    for side, path in zip(("left", "right"), paths):
        with path.open("wb") as out:
            for i in range(count):
                tile = picture(i, side, depth)
                effective = render(tile, peak, gamma) if hdr else tile
                if hdr:
                    independent = render(tile, peak, gamma, continuity=True)
                    assert np.max(abs(effective.astype(int)-independent)) <= 1
                for plane in planes(effective, hdr):
                    np.tile(plane, factor).tofile(out)
    scores, mean, area, lib, pooled = standalone(directory, model, width, height, 8 if depth == 8 else 10,
                                                 fps, hdr, paths, count, distance is None)
    assert np.ptp(scores) > 1, "degenerate test pattern"
    worst = 0
    variants = [("hlg", "hlg"), ("pq", "pq"), ("hlg", "pq")] if hdr else [("bt709", "bt709")]
    for pair in variants:
        def source(i, side):
            tile = picture(i, side, depth)
            if pair[side == "right"] == "pq":
                tile = render(tile, peak, gamma)
            return np.tile(tile, (*factor, 1)).tobytes()

        for mode in ("buffer", "capture"):
            records = sequence(worker, width, height, count, source, mode=mode, fps=fps, depth=depth,
                               origin=-1000000, vmaf_distance=distance, transfers=pair, levels=(levels, levels),
                               metrics="vmaf,pu21-psnr" if hdr else "vmaf,psnr")
            assert records[-1]["status"] == "ok", records
            meta, = (r for r in records if r["op"] == "MODEL")
            assert meta["text-id"] == stem and meta["hash-sha256"] == digest
            assert meta["text-color-ref"] == meta["text-color-dist"] == (COLOR if hdr else "unset")
            assert meta["text-commit"].startswith("74f930d") and meta["text-libvmaf"] and meta["text-chroma"] == "420"
            assert int(meta["uint-depth"]) == (8 if depth == 8 else 10)
            assert tuple(int(meta["uint-fps-"+key]) for key in ("num", "den")) == fps
            results = [r for r in records if r.get("metric") == "vmaf"]
            values = [float(r["value"]) for r in results if r["op"] == "SCORE"]
            summary = results[-1]
            assert summary["op"] == "SUMMARY" and int(summary["samples"]) == count
            actual = values + [float(summary["value"]), float(summary["qcs"])]
            np.testing.assert_allclose(actual, scores + [mean, area], atol=1e-6, rtol=0)
            np.testing.assert_allclose(actual, lib + [pooled, qcs(lib, 70, 100)], atol=1e-5, rtol=0)
            assert int(summary["worst-index"]) == int(np.argmin(values))
            worst = max(worst, max(abs(a-b) for a, b in zip(values, scores)))
    if hdr:
        # A tag-only implementation should fail this negative control.
        def mislabeled(i, side):
            return np.tile(picture(i, side, depth), (*factor, 1)).tobytes()
        wrong = sequence(worker, width, height, count, mislabeled, fps=fps, metrics="vmaf",
                         transfers=("pq", "pq"), vmaf_distance=distance, levels=(levels, levels))
        wrong = [float(r["value"]) for r in wrong if r["op"] == "SCORE"]
        assert max(abs(a-b) for a, b in zip(wrong, scores)) > .1
    print(f"PASS {stem} RGB{depth*3} {fps[0]}/{fps[1]} {count} pairs, {len(variants)*2} runs, "
          f"max frame delta {worst:.3g}, mean {mean:.6f}, QCS {area:.6f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uhd", action="store_true", help="also qualify the 2160p model families")
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--distances", action="store_true", help="also check alternate viewing distances")
    parser.add_argument("--hdr-only", action="store_true")
    args = parser.parse_args()
    if args.frames < 3:
        parser.error("use at least three frames")
    with tempfile.TemporaryDirectory() as temp, Worker("none") as worker:
        for height in ([1080, 2160] if args.uhd else [1080]):
            cases = [((30, 1), 16, True, 1000), ((30001, 1000), 16, True, 600)]
            if not args.hdr_only:
                cases += [((30000, 1001), 8, False, 1000), ((60000, 1001), 16, False, 1000)]
            for fps, depth, hdr, peak in cases:
                check(worker, Path(temp), height, fps, depth, hdr, args.frames, peak)
                if args.distances:
                    check(worker, Path(temp), height, fps, depth, hdr, args.frames, peak,
                          "5h" if height == 1080 else "3h")


if __name__ == "__main__":
    main()
