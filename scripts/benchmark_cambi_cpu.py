#!/usr/bin/env python3
"""CPU-only HD/UHD CAMBI oracle + performance fixture generator; optional GPU result verifier.

No CUDA or NVDEC is invoked. The future runner must decode/score these same assets,
produce the JSON contract checked by verify() below, and pass --gpu-results.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import test_cambi_numeric as ref

PRESETS = {"hd": (1920,1080), "uhd": (3840,2160)}
N = 3
ROOT = Path(__file__).resolve().parents[1]
PIN = "74f930d17de8c58e7c2ce55e2b897b0030ebd8ef"

def run(cmd, env=None):
    return subprocess.run(["nice","-n","19",*map(str,cmd)], env=env,
                          capture_output=True,text=True,check=True,timeout=180)

def digest(path):
    with path.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()

def write_frames(path,w,h):
    uv=struct.pack("<H",512)*(w*h//4)
    with path.open("wb") as out:
        for lo,hi,step in ((128,320,1),(128,640,4),(320,640,2)):
            row=[lo+(round((hi-lo)*x/(w-1))//step)*step for x in range(w)]
            out.write(struct.pack("<"+"H"*w,*row)*h);out.write(uv);out.write(uv)

def oracle(raw,w,h):
    js=raw.with_suffix(".oracle.json")
    run([ref.VMAF,"-r",raw,"-d",raw,"-w",w,"-h",h,"-p","420","-b",10,
         "--no_prediction","--feature","cambi","--threads",1,"--frame_cnt",N,
         "--json","-o",js,"--quiet"])
    d=json.loads(js.read_text())
    frames=[v["metrics"]["cambi"] for v in d["frames"]]
    pools=[d["pooled_metrics"]["cambi"][k] for k in ref.POOLS]
    ref.check(len(frames)==N and len(set(frames))>1,"nonuniform oracle fixture")
    return frames,pools

def profile(path,w,h,expected,mode,compressed=False):
    cmd=[ref.PIX,"--metrics","cambi","--device","cpu","--threads",2 if mode=="async" else 1,
         "-v",1,"-t",path]
    cmd+=["--decode","cpu"] if compressed else ["-s",f"{w}x{h}","-f","420p:10"]
    if mode=="sync": cmd+=["--cambi-window-frames",N]
    env={**os.environ,"PIXVQA_CAMBI_PROFILE":"1","CUDA_VISIBLE_DEVICES":"","NVIDIA_VISIBLE_DEVICES":"none"}
    start=time.perf_counter(); result=run(cmd,env);wall=time.perf_counter()-start
    ref.parity(f"{path.name} {mode}",result,expected,n=N) # one complete window
    line=next(s for s in result.stderr.splitlines() if "pixvqa-cambi-profile:" in s)
    fields=dict(token.split("=",1) for token in line.split()[1:])
    ref.check(fields["mode"]==mode and int(fields["frames"])==N,"profile fields")
    return {"input":path.name,"mode":mode,"wall_ms":1000*wall,"fps":N/wall,"profile":fields,
            "h2d_bytes":0,"d2h_bytes":0}

def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    cases=[]
    for name,(w,h) in PRESETS.items():
        raw=out/f"{name}.yuv"; write_frames(raw,w,h)
        expected=oracle(raw,w,h)
        hevc=out/f"{name}.mkv"; decoded=out/f"{name}.decoded.yuv"
        run([ref.FFMPEG,"-hide_banner","-loglevel","error","-y","-f","rawvideo",
             "-pixel_format","yuv420p10le","-video_size",f"{w}x{h}","-framerate",30,"-i",raw,
             "-c:v","libx265","-preset","ultrafast","-threads","1","-x265-params",
             "lossless=1:bframes=0:pools=1:frame-threads=1:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
             "-pix_fmt","yuv420p10le","-color_range","tv","-color_trc","bt709",hevc])
        run([ref.FFMPEG,"-hide_banner","-loglevel","error","-y","-threads","1","-i",hevc,
             "-map","0:v:0","-pix_fmt","yuv420p10le","-f","rawvideo","-threads","1",decoded])
        sha=digest(raw)
        ref.check(digest(decoded)==sha,"lossless HEVC did not round-trip")
        decoded.unlink()
        rows=[profile(raw,w,h,expected,"sync"),profile(raw,w,h,expected,"async"),
              profile(hevc,w,h,expected,"sync",True)]
        cases.append({"id":name,"width":w,"height":h,"bit_depth":10,"frames":N,
                      "raw":raw.name,"raw_sha256":sha,"hevc":hevc.name,"hevc_sha256":digest(hevc),
                      "oracle_scores":expected[0],"oracle_pools":dict(zip(ref.POOLS,expected[1])),
                      "cpu":rows})
    manifest={"libvmaf_commit":PIN,"cases":cases,
              "note":"Three-frame synthetic smoke test, not representative steady-state throughput. GPU not executed."}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))

def verify(out,results):
    m=json.loads((out/"manifest.json").read_text())
    rows=json.loads(results.read_text())
    by_key={(r["id"],r["path"]):r for r in rows}
    ref.check(len(rows)==len(by_key)==2*len(m["cases"]),"required raw-upload and nvdec-resident results per size")
    for case in m["cases"]:
        for path in ("raw-upload","nvdec-resident"):
            row=by_key[case["id"],path]
            source_hash=case["raw_sha256" if path=="raw-upload" else "hevc_sha256"]
            ref.check(row["input_sha256"]==source_hash,"fixture hash")
            ref.check(row["decoded_raw_sha256"]==case["raw_sha256"],"decoded pixels changed")
            a,b=row["scores"],case["oracle_scores"]
            ref.check(len(a)==len(b) and all(math.isfinite(x) and abs(x-y)<=ref.TOL for x,y in zip(a,b)),"oracle parity")
            for key in ref.POOLS:
                x,y=row["pools"][key],case["oracle_pools"][key]
                ref.check(math.isfinite(x) and abs(x-y)<=ref.TOL,"pooled oracle parity: "+key)
            for key in ("decode_ms","h2d_ms","d2h_ms","score_ms","wall_ms"):
                ref.check(math.isfinite(row[key]) and row[key]>=0,"invalid timing "+key)
            ref.check(row["wall_ms"]>0 and row["score_ms"]>0,"missing timing")
            for key in ("h2d_bytes","d2h_bytes"):
                ref.check(isinstance(row[key],int) and row[key]>=0,"invalid byte count")
            if path=="nvdec-resident":
                ref.check(row["h2d_bytes"]==0 and row["d2h_bytes"]<=8*case["frames"],
                          "resident scoring transferred more than scalar scores")
            print(f"PASS supplied {case['id']} {path}: {1000*case['frames']/row['wall_ms']:.2f} fps")
    print("Result JSON passes contract; independent CUDA event/transfer trace still required.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,default=ROOT/"reports"/"cambi_hd_uhd")
    ap.add_argument("--gpu-results",type=Path,help="Validate supplied results only; never launch GPU.")
    a=ap.parse_args()
    if a.gpu_results: verify(a.output_dir,a.gpu_results)
    else: prepare(a.output_dir)
if __name__=="__main__":
    main()
