#!/usr/bin/env python3
"""Explicit bounded GPU CAMBI regression; prepare fixtures with benchmark_cambi_cpu.py."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import test_cambi_numeric as ref

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", type=Path, default=ROOT/"reports/cambi_hd_uhd")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"reports/cambi_cuda")
    ap.add_argument("--pixvqa", type=Path, default=ROOT/"build/full/pixvqa")
    ap.add_argument("--harness", type=Path, default=ROOT/"build/cuda/cambi_cuda_harness")
    ap.add_argument("--eotf", choices=("bt1886","pq"), default="bt1886")
    a = ap.parse_args()
    pq = a.eotf == "pq"
    feature = "cambi=cambi_eotf=pq" if pq else "cambi"
    key = "cambi_ceot_pq" if pq else "cambi"
    out = a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    cases = json.loads((a.fixtures/"manifest.json").read_text())["cases"]
    w=h=216
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    rng=np.random.default_rng(120)
    for bits in ((10,) if pq else (10,8)):
        d=np.uint8 if bits==8 else np.dtype("<u2")
        raw=out/f"small{bits}.yuv"
        with raw.open("wb") as f:
            for frame in (128+xx//3+yy//9,128+(xx//12)*4+(yy//16)*2,
                          np.clip(128+xx//3+yy//8+rng.integers(-3,4,(h,w)),0,1023)):
                f.write((frame//(4 if bits==8 else 1)).astype(d).tobytes())
                f.write(np.full(w*h//2,1<<(bits-1),dtype=d).tobytes())
        oracle=out/f"small{bits}.oracle.json"
        ref.run([ref.VMAF,"-r",raw,"-d",raw,"-w",w,"-h",h,"-p","420","-b",bits,
                 "--no_prediction","--feature",feature,"--threads",1,"--frame_cnt",3,
                 "--json","-o",oracle,"--quiet"])
        j=json.loads(oracle.read_text())
        cases.append(dict(id=f"small{bits}",width=w,height=h,bit_depth=bits,frames=3,
                          raw=str(raw.resolve()),oracle_scores=[v["metrics"][key] for v in j["frames"]],
                          oracle_pools=j["pooled_metrics"][key]))
    # Selection-specific adversarial inputs: all-zero score, repeated ties,
    # non-multiple pitches/tile edges, and dense/sparse mask transitions.
    w,h=218,234
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    raw=out/"selection10.yuv"
    with raw.open("wb") as f:
        for frame in (np.full((h,w),128),
                      128+xx//14+2*(yy//17),
                      np.where(yy<h//2,128+xx//7,320+(xx//9)*2+(yy%5))):
            f.write(frame.astype("<u2").tobytes())
            f.write(np.full(w*h//2,512,dtype="<u2").tobytes())
    oracle=out/"selection10.oracle.json"
    ref.run([ref.VMAF,"-r",raw,"-d",raw,"-w",w,"-h",h,"-p","420","-b",10,
             "--no_prediction","--feature",feature,"--threads",1,"--frame_cnt",3,
             "--json","-o",oracle,"--quiet"])
    j=json.loads(oracle.read_text())
    values=[v["metrics"][key] for v in j["frames"]]
    ref.check(values[0]==0,"uniform fixture must score zero")
    cases.append(dict(id="selection10",width=w,height=h,bit_depth=10,frames=3,
                      raw=str(raw.resolve()),oracle_scores=values,
                      oracle_pools=j["pooled_metrics"][key]))
    if pq:
        cases = [c for c in cases if c["bit_depth"] == 10]
        # Recompute oracle for the exact same raw inputs; retain the prior SDR
        # fixture manifest and oracle results untouched.
        for c in cases:
            oracle = out/f'{c["id"]}.pq.oracle.json'
            raw = a.fixtures/c["raw"]
            ref.run([ref.VMAF,"-r",raw,"-d",raw,"-w",c["width"],"-h",c["height"],
                     "-p","420","-b",10,"--no_prediction","--feature",feature,"--threads",1,
                     "--frame_cnt",c["frames"],"--json","-o",oracle,"--quiet"])
            j = json.loads(oracle.read_text())
            c["oracle_scores"] = [v["metrics"][key] for v in j["frames"]]
            c["oracle_pools"] = j["pooled_metrics"][key]
    count=0
    check_geometry = not any(key in os.environ for key in (
        "PIXVQA_CAMBI_CUDA_EXPERIMENT", "PIXVQA_CAMBI_CUDA_TILE_ROWS",
        "PIXVQA_CAMBI_CUDA_COLUMN_THREADS"))
    pipeline=(os.environ.get("PIXVQA_CAMBI_CUDA_PIPELINE") or "1")=="1"
    env=dict(os.environ,PIXVQA_CAMBI_PROFILE="1")
    for c in cases:
        id,w,h,b,n=c["id"],c["width"],c["height"],c["bit_depth"],c["frames"]
        expected=c["oracle_scores"],[c["oracle_pools"][k] for k in ref.POOLS]
        raw=a.fixtures/c["raw"]
        # Harness requires 5 GiB free; each run scores at most three frames.
        p=ref.run([a.harness,raw,w,h,b,n,a.eotf])
        (out/f"{id}.harness.log").write_text(p.stdout+p.stderr)
        actual=[float(s) for s in re.findall(r"resident=([\d.]+)",p.stdout)]
        ref.check(len(actual)==n and max(abs(x-y) for x,y in zip(actual,expected[0]))<=ref.TOL,"device oracle parity")
        if pipeline:
            ref.check("PASS pipeline:" in p.stdout, "async lifetime checks missing")
        count+=1
        paths=[("raw",raw)]
        if "hevc" in c:
            paths += [("cpu",a.fixtures/c["hevc"]),("gpu",a.fixtures/c["hevc"])]
        for dec,path in paths:
            cmd=[a.pixvqa,"--metrics","cambi","--device","gpu","--cambi-eotf",a.eotf,"-v",1,"-n",n,
                 "-t",path,"-s",f"{w}x{h}","-f",f"420p:{b}"]
            if dec!="raw": cmd += ["--decode",dec]
            p=subprocess.run([str(x) for x in cmd],capture_output=True,text=True,timeout=30,env=env)
            (out/f"{id}.cli.{dec}.log").write_text(p.stdout+p.stderr)
            ref.check(p.returncode==0 and "backend=cuda-native" in p.stdout,p.stdout+p.stderr)
            ref.parity(f"{id} {dec}",p,expected,n=n,eotf=a.eotf)
            line=next(l for l in p.stderr.splitlines() if "pixvqa-cambi-profile:" in l)
            if dec=="gpu":
                ref.check("staging=0.000ms" in line,"unexpected host staging")
                ref.check(("CAMBI-PIPELINE: nvdec-resident" in p.stdout)==pipeline,
                          "unexpected pipeline selection")
            print(line)
            count+=1
            if check_geometry and dec=="gpu" and (w,h) in ((1920,1080),(3840,2160)):
                # Default must actually select the measured layout. Confirm
                # via allocated scratch, not timing, and check both overrides
                # against the same per-frame and pooled upstream oracle.
                def scratch(proc):
                    m=re.search(r"initial_scratch_bytes=(\d+)",proc.stderr)
                    ref.check(m is not None,"missing initial CAMBI scratch")
                    return int(m.group(1))
                actual=scratch(p)
                measured={}
                for rows in ((64,128) if pq and h == 2160 else (32,128)):
                    override=dict(env,PIXVQA_CAMBI_CUDA_TILE_ROWS=str(rows),
                                  PIXVQA_CAMBI_CUDA_COLUMN_THREADS="128")
                    q=subprocess.run([str(x) for x in cmd],capture_output=True,
                                     text=True,timeout=30,env=override)
                    (out/f"{id}.geometry-{rows}.log").write_text(q.stdout+q.stderr)
                    ref.check(q.returncode==0 and "backend=cuda-native" in q.stdout,
                              q.stdout+q.stderr)
                    ref.parity(f"{id} geometry {rows}",q,expected,n=n,eotf=a.eotf)
                    measured[rows]=scratch(q)
                    count+=1
                selected = 64 if pq and h == 2160 else 32
                ref.check(actual==measured[selected] and actual<=512*1024*1024 and measured[128]<measured[min(measured)],
                          f"{id} incorrect default or budget: {actual}, {measured}")
    hd=next(c for c in cases if c["id"]=="hd")
    expected=hd["oracle_scores"],[hd["oracle_pools"][k] for k in ref.POOLS]
    cmd=[a.pixvqa,"--device","gpu","--decode","gpu","-t",a.fixtures/hd["hevc"],
         "-s","1920x1080","-f","420p:10","--cambi-eotf",a.eotf,"-v",1,"-n",3]
    for label,extra in (("mixed-psnr",["--metrics","psnr,cambi","-r",a.fixtures/hd["raw"]]),
                        ("nvdec-window",["--metrics","cambi","--cambi-window-frames",3])):
        p=ref.run([*cmd,*extra])
        (out/f"hd.{label}.log").write_text(p.stdout+p.stderr)
        ref.check("backend=cuda-native" in p.stdout,"CUDA backend not used")
        ref.parity(label,p,expected,eotf=a.eotf)
        ref.check("CAMBI-PIPELINE: nvdec-resident" not in p.stdout,
                  "mixed metrics/live must not defer score completion")
        count+=1
    # Common reporting for a finite NVDEC file must retain canonical pools
    # and frame scores with the selected CUDA backend.
    baseline=ref.run([*cmd,"--metrics","cambi"])
    windowed=ref.run([*cmd,"--metrics","cambi","--window-frames",2])
    (out/"hd.batch-window.log").write_text(windowed.stdout+windowed.stderr)
    ref.check("backend=cuda-native" in windowed.stdout and "Summary:" in windowed.stdout and
              "CAMBI-STREAM:" not in windowed.stdout, "finite NVDEC reporting path")
    frame_re=ref.PQ_FRAME_RE if pq else ref.FRAME_RE
    ref.check(frame_re.findall(baseline.stdout)==frame_re.findall(windowed.stdout),"finite NVDEC frame parity")
    summary=lambda p: p.stdout.split("Summary:")[1].split("Total frames:")[0]
    ref.check(summary(baseline)==summary(windowed),"finite NVDEC canonical clip parity")
    count+=1
    if pipeline:
        # Check last pending score drains at a frame limit and at natural EOF.
        # Obtain exact subset pools directly from the pinned upstream CLI.
        raw=a.fixtures/hd["raw"]
        for requested,actual_n in ((1,1),(2,2),(10,3)):
            oracle=out/f"hd-prefix-{requested}.oracle.json"
            ref.run([ref.VMAF,"-r",raw,"-d",raw,"-w",1920,"-h",1080,"-p","420","-b",10,
                     "--no_prediction","--feature",feature,"--threads",1,"--frame_cnt",actual_n,
                     "--json","-o",oracle,"--quiet"])
            j=json.loads(oracle.read_text())
            expected=([f["metrics"][key] for f in j["frames"]],
                      [j["pooled_metrics"][key][k] for k in ref.POOLS])
            # The existing cmd ends with -n 3.
            p=ref.run([*cmd[:-2],"-n",requested,"--metrics","cambi"])
            (out/f"hd.pipeline-prefix-{requested}.log").write_text(p.stdout+p.stderr)
            ref.check("CAMBI-PIPELINE: nvdec-resident" in p.stdout,"pipeline not selected")
            ref.parity(f"pipeline {requested}",p,expected,n=actual_n,eotf=a.eotf)
            count+=1
    print(f"PASS {count} CUDA cases; max printed CLI error={ref.MAX_ERROR:.9g}")
if __name__=="__main__":
    main()
