#!/usr/bin/env python3
"""Device-admitted CAMBI-only serial vs one-frame-overlap real HD/UHD benchmark.

All GPU execution is explicitly gated; no metrics/kernels are promoted.
Synthetic pinned-CLI, pitched overwrite/lifetime and live FIFO tests precede
real-source runs. CPU reference uses the same pinned libvmaf extractor.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import test_cambi_numeric as ref

ROOT = Path(__file__).resolve().parents[1]
MARKER = "CAMBI-PIPELINE: nvdec-resident"
PIN = "74f930d17de8c58e7c2ce55e2b897b0030ebd8ef"


def run(cmd, env, log, timeout=900):
    start = time.monotonic()
    p = subprocess.run([str(x) for x in cmd], env=env, capture_output=True,
                       text=True, timeout=timeout)
    wall = time.monotonic() - start
    log.write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"failed {log}: {p.stderr[-1500:]}")
    return p, wall


def probe(path, size, env):
    ffprobe = env.get("PIXVQA_TEST_FIXTURE_FFPROBE", "ffprobe")
    p = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                        "-show_streams", "-of", "json", str(path)],
                       text=True, capture_output=True, check=True, timeout=30, env=env)
    s = json.loads(p.stdout)["streams"][0]
    if (s["width"], s["height"]) != size or s["pix_fmt"] != "yuv420p10le" or s["codec_name"] not in ("hevc", "av1"):
        raise ValueError(f"{path}: require {size} 10-bit 4:2:0 HEVC/AV1")
    fps = Fraction(s["avg_frame_rate"])
    if fps <= 0:
        raise ValueError(f"{path}: valid frame rate required")
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path), "sha256": sha, "stream": s, "fps": float(fps)}


def profile(p, n):
    line = next(x for x in p.stderr.splitlines() if x.startswith("pixvqa-cambi-profile:"))
    fields = dict(x.split("=", 1) for x in line.split()[1:])
    ref.check(int(fields["frames"]) == n, "profile frame count")
    return fields


def validate(p, expected, n):
    actual = ref.parse(p, n=n)
    diffs = [abs(a-b) for xs, ys in zip(actual, expected) for a, b in zip(xs, ys)]
    error = max(diffs)
    ref.check(error <= ref.TOL, f"real-source parity failure: {error:.9g}")
    return error


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute-gpu", action="store_true")
    ap.add_argument("--hd", type=Path, required=True)
    ap.add_argument("--uhd", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--target-fps", type=float, default=50.0)
    ap.add_argument("--all-kernels", action="store_true",
                    help="test radix, mask and combined candidates in both serial and overlap modes")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"reports/cambi_pipeline/gpu")
    ap.add_argument("--fixtures", type=Path, default=ROOT/"reports/cambi_hd_uhd")
    ap.add_argument("--pixvqa", type=Path, default=ROOT/"build/full/pixvqa")
    ap.add_argument("--cpu", type=Path, default=ROOT/"build/swdec/pixvqa")
    ap.add_argument("--harness", type=Path, default=ROOT/"build/cuda/cambi_cuda_harness")
    a = ap.parse_args()
    if not a.execute_gpu:
        ap.error("GPU execution requires --execute-gpu after protected workloads have finished")
    if not 600 <= a.frames <= 3000 or not 2 <= a.repeats <= 10 or not 0 < a.target_fps <= 240:
        ap.error("require 600-3000 frames, 2-10 repeats, target FPS in (0,240]")
    base = dict(os.environ, PIXVQA_CAMBI_PROFILE="1")
    for key in ("PIXVQA_CAMBI_CUDA_PIPELINE", "PIXVQA_CAMBI_CUDA_EXPERIMENT",
                "PIXVQA_CAMBI_CUDA_PROFILE_PHASES"):
        base.pop(key, None)
    # No GPU work before both source specifications pass.
    clips = {name: probe(path.resolve(), size, base) for name,path,size in
             (("hd", a.hd, (1920,1080)), ("uhd", a.uhd, (3840,2160)))}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    modes = [("serial", "0", "baseline"), ("overlap", "1", "baseline")]
    if a.all_kernels:
        # Compare the complete factorial design, not just the optimization
        # combinations using the asynchronous path.
        modes.extend(("serial-"+k, "0", k) for k in ("radix","mask","both"))
        modes.extend(("overlap-"+k, "1", k) for k in ("radix","mask","both"))
    import shutil
    nvidia_smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    dev_info = subprocess.run([nvidia_smi, "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"], env=base, capture_output=True,
                              text=True, timeout=20)
    if dev_info.returncode:
        # WSL may not expose the tool through the caller's PATH.
        dev_info = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi","--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader"], env=base, capture_output=True,
                                  text=True, timeout=20, check=True)
    rows = []
    for name, pipeline, kernel in modes:
        e = dict(base, PIXVQA_CAMBI_CUDA_PIPELINE=pipeline,
                 PIXVQA_CAMBI_CUDA_EXPERIMENT=kernel)
        q = a.output_dir/("qa-"+name)
        q.mkdir()
        run([sys.executable, ROOT/"scripts/test_cambi_cuda.py", "--fixtures", a.fixtures,
             "--pixvqa", a.pixvqa, "--harness", a.harness, "--output-dir", q],
            e, q/"regression.log")
        if pipeline == "1":
            run([sys.executable, ROOT/"scripts/test_cambi_live.py"],
                dict(e, PIXVQA_BIN=str(a.pixvqa), PIXVQA_CAMBI_TEST_DEVICE="gpu"), q/"live.log")
        print(f"PASS device parity/lifetime {name}", flush=True)
    cpu_env = dict(base, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none")
    for size, meta in clips.items():
        common = ["--metrics","cambi","-t",meta["path"],"-n",a.frames,"-v",1,"--threads",1]
        p, wall = run([a.cpu,*common,"--device","cpu","--decode","cpu"], cpu_env,
                      a.output_dir/f"{size}-cpu.log")
        ref.check("backend=cpu" in p.stdout and f"commit={PIN}" in p.stdout,"CPU reference provenance")
        expected = ref.parse(p, n=a.frames)
        rows.append({"size":size,"mode":"cpu","wall_sec":wall,
                     "fps":a.frames/wall,"profile":profile(p,a.frames)})
        for i in range(a.repeats):
            for name,pipeline,kernel in (modes if i%2==0 else modes[::-1]):
                e = dict(base, PIXVQA_CAMBI_CUDA_PIPELINE=pipeline, PIXVQA_CAMBI_CUDA_EXPERIMENT=kernel)
                p, wall = run([a.pixvqa,*common,"--device","gpu","--decode","gpu"], e,
                              a.output_dir/f"{size}-{i+1:02d}-{name}.log")
                ref.check("backend=cuda-native" in p.stdout and (MARKER in p.stdout)==(pipeline=="1"),
                          "backend or overlap mode mismatch")
                error = validate(p, expected, a.frames)
                prof = profile(p,a.frames)
                ref.check(prof["staging"] == "0.000ms","unexpected host staging")
                ref.check(prof["mode"] == ("overlap" if pipeline=="1" else "sync"), "wrong profile mode")
                scratch = int(re.search(r"initial_scratch_bytes=(\d+)",p.stderr).group(1))
                rows.append({"size":size,"mode":name,"repeat":i+1,"wall_sec":wall,
                             "fps":a.frames/wall,"profile":prof,"initial_scratch_bytes":scratch,
                             "max_printed_error":error})
                print(f"PASS {size} {name} {i+1} fps={a.frames/wall:.2f} error={error:.9g}", flush=True)
    summary = {}
    for size in clips:
        summary[size]={}
        for name,_,_ in modes:
            r=[x for x in rows if x["size"]==size and x["mode"]==name]
            fps=[x["fps"] for x in r]
            summary[size][name]={"median_fps":statistics.median(fps),"min_fps":min(fps),
                                 "all_runs_at_target":min(fps)>=a.target_fps,
                                 "source_fps":clips[size]["fps"],
                                 "all_runs_at_source_fps":min(fps)>=clips[size]["fps"],
                                 "max_printed_error":max(x["max_printed_error"] for x in r),
                                 "initial_scratch_bytes":r[0]["initial_scratch_bytes"]}
    report={"commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "libvmaf_pin":PIN,"gpu":dev_info.stdout.strip(),"clips":clips,"frames":a.frames,
            "target_fps":a.target_fps,"summary":summary,"runs":rows,
            "note":"End-to-end subprocess FPS includes init and output. Profile phases may overlap; not additive. "
                   "Resident staging is zero; score readback is one 8-byte scalar/frame. Scratch excludes decoder/driver allocations. "
                   "No automatic promotion; this measures single-stream throughput, not live latency or Prime load."}
    (a.output_dir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
