#!/usr/bin/env python3
"""Run bounded CUDA CAMBI A/B after GPU admission; no implicit execution.

The four modes independently evaluate exact radix selection and separable
integer masking. The default production path is NOT changed by this script.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import test_cambi_numeric as ref

ROOT=Path(__file__).resolve().parents[1]
MODES=("baseline","radix","mask","both")
PHASES=("resident_score_ms","preprocess_ms","mask_ms","filter_ms","contrast_ms","pool_ms","d2h_ms","scratch")

def timed(cmd,env,log,timeout):
    t=time.monotonic()
    p=subprocess.run([str(x) for x in cmd],env=env,capture_output=True,text=True,timeout=timeout)
    elapsed=time.monotonic()-t
    log.write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(f"FAILED {log}: {p.stderr[-2000:]}")
    return p,elapsed

def phase_rows(path):
    rows=[]
    for line in path.read_text().splitlines():
        if not line.startswith("frame="): continue
        vals=dict(re.findall(r"(\w+)=([+-]?[0-9.]+)",line))
        row={k:float(vals[k]) for k in PHASES}
        if any(v<0 for v in row.values()): raise RuntimeError(f"unprofiled phase: {path}")
        rows.append(row)
    if len(rows)!=3: raise RuntimeError(f"expected 3 frames: {path}")
    return rows

def parse_profile(p):
    line=next(x for x in p.stderr.splitlines() if "pixvqa-cambi-profile:" in x)
    vals=dict(x.split("=",1) for x in line.split()[1:])
    return vals

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute-gpu",action="store_true",help="explicitly authorize device execution after training")
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--fixtures",type=Path,default=ROOT/"reports/cambi_hd_uhd")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"reports/cambi_perf/gpu-ab")
    ap.add_argument("--pixvqa",type=Path,default=ROOT/"build/full/pixvqa")
    ap.add_argument("--harness",type=Path,default=ROOT/"build/cuda/cambi_cuda_harness")
    ap.add_argument("--clip",type=Path,action="append",default=[],help="optional 10-bit SDR HEVC/AV1 real clip; repeat for multiple")
    ap.add_argument("--frames",type=int,default=150,help="real-clip prefix length")
    a=ap.parse_args()
    if not a.execute_gpu: ap.error("GPU execution requires --execute-gpu; wait until training is finished")
    if not 1<=a.repeats<=10 or not 1<=a.frames<=3000: ap.error("bounded repeats 1-10, frames 1-3000")
    a.output_dir.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PIXVQA_CAMBI_PROFILE="1")
    env.pop("PIXVQA_CAMBI_CUDA_EXPERIMENT",None)
    env["PIXVQA_CAMBI_CUDA_PIPELINE"]="0"  # isolate kernel A/B from decoder overlap
    env.pop("PIXVQA_CAMBI_CUDA_PROFILE_PHASES",None)
    rows=[]
    commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    # Each mode passes identical pinned CLI regression first. Use mirrored
    # order on alternating repeats to reduce drift from warmup/temperature.
    for i in range(a.repeats):
        for mode in (MODES if i%2==0 else MODES[::-1]):
            out=a.output_dir/f"{i+1:02d}-{mode}";out.mkdir()
            e=dict(env,PIXVQA_CAMBI_CUDA_EXPERIMENT=mode,PIXVQA_CAMBI_CUDA_PROFILE_PHASES="1")
            p,_=timed([sys.executable,ROOT/"scripts/test_cambi_cuda.py","--fixtures",a.fixtures,
                       "--output-dir",out,"--pixvqa",a.pixvqa,"--harness",a.harness],e,out/"regression.log",240)
            for size in ("hd","uhd"):
                rows.append(dict(repeat=i+1,mode=mode,size=size,frames=phase_rows(out/f"{size}.harness.log")))
            print(f"PASS repeat={i+1} mode={mode}",flush=True)
    summary={}
    for size in ("hd","uhd"):
        summary[size]={}
        for mode in MODES:
            data=[f for r in rows if r["size"]==size and r["mode"]==mode for f in r["frames"]]
            summary[size][mode]={k:statistics.median(f[k] for f in data) for k in PHASES}
    real=[]
    for idx,clip in enumerate(a.clip):
        common=[a.pixvqa,"--metrics","cambi","-t",clip,"-n",a.frames,"-v",1,"--threads",1]
        cpu_env=dict(env,CUDA_VISIBLE_DEVICES="",NVIDIA_VISIBLE_DEVICES="none")
        p,elapsed=timed([*common,"--device","cpu","--decode","cpu"],cpu_env,a.output_dir/f"real-{idx}-cpu.log",300)
        expected=ref.parse(p,n=a.frames)
        real.append(dict(clip=str(clip),mode="cpu",wall_sec=elapsed,profile=parse_profile(p)))
        for i in range(a.repeats):
            for mode in (MODES if i%2==0 else MODES[::-1]):
                e=dict(env,PIXVQA_CAMBI_CUDA_EXPERIMENT=mode)
                p,elapsed=timed([*common,"--device","gpu","--decode","gpu"],e,
                                a.output_dir/f"real-{idx}-{i+1}-{mode}.log",300)
                ref.check("backend=cuda-native" in p.stdout,"not CUDA CAMBI")
                ref.parity(f"real {idx} {mode}",p,expected,n=a.frames)
                profile=parse_profile(p)
                ref.check(profile["staging"]=="0.000ms","real clip must use resident 10-bit path")
                real.append(dict(clip=str(clip),repeat=i+1,mode=mode,wall_sec=elapsed,profile=profile))
    report=dict(commit=commit,repeats=a.repeats,summary=summary,rows=rows,real=real,
                note="Synthetic phase times are instrumented; real-clip profiles do not enable phase events. No automatic promotion.")
    (a.output_dir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    main()
