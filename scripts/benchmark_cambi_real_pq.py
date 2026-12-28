#!/usr/bin/env python3
"""Matched standalone CAMBI PQ oracle, real HEVC decode and phase timings.

Run GPU mode ONLY on an idle, explicitly authorized GPU. The decoder dump pass
is never included in measured throughput. Each input must be native limited
10-bit 4:2:0 PQ, HD or UHD. No tone mapping, range conversion or HDR-VMAF.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
import test_cambi_numeric as ref

def sha_luma(path, w, h, n):
    y_bytes = w*h*2
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for _ in range(n):
            y = f.read(y_bytes)
            uv = f.read(y_bytes//2)
            ref.check(len(y)==y_bytes and len(uv)==y_bytes//2, "short decoded picture")
            digest.update(y)
        ref.check(not f.read(1), "unexpected extra frames")
    return digest.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hd", type=Path, required=True)
    ap.add_argument("--uhd", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--pixvqa", type=Path, default=ref.PIX)
    ap.add_argument("--device", choices=("cpu","gpu"), default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--harness", type=Path)
    ap.add_argument("--resident-bench", type=Path, help="optional preloaded GPU ring benchmark executable")
    ap.add_argument("--resident-iterations", type=int, default=120)
    a = ap.parse_args()
    ref.check(not (a.harness or a.resident_bench) or a.device=="gpu", "GPU harnesses require explicit gpu mode")
    ref.check(3 <= a.frames <= 120 and a.threads>=1, "frames 3..120 and threads >=1")
    version = ref.run([ref.VMAF,"--version"])
    ref.check("74f930d" in version.stdout + version.stderr, "pinned libvmaf required")
    out = a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ, PIXVQA_CAMBI_PROFILE="1", PIXVQA_CAMBI_DIRECT_RAW="1")
    env.pop("PIXVQA_DECODE_YUV", None)
    results = []
    def run_timed(key, cmd, extra=None):
        e = dict(env, **(extra or {}))
        timer = out/f"{key}.rss"
        t = time.perf_counter()
        p = subprocess.run(["/usr/bin/time","-f","%M","-o",str(timer),*map(str,cmd)],
                           capture_output=True,text=True,timeout=240,env=e)
        elapsed = time.perf_counter()-t
        (out/f"{key}.log").write_text(p.stdout+p.stderr)
        ref.check(p.returncode==0, f"{key}: {p.stdout} {p.stderr}")
        phase = [l for l in p.stderr.splitlines() if "pixvqa-cambi-profile:" in l
                 or "initial_scratch_bytes=" in l]
        row = dict(case=key, seconds=elapsed, fps=a.frames/elapsed,
                   peak_rss_kib=int(timer.read_text().strip()), phases=phase)
        return p,row
    for name,src,w,h in (("hd",a.hd,1920,1080),("uhd",a.uhd,3840,2160)):
        probe = json.loads(ref.run(["ffprobe","-v","error","-select_streams","v:0",
            "-show_entries","stream=width,height,pix_fmt,color_range,color_transfer,codec_name",
            "-of","json",src]).stdout)["streams"][0]
        ref.check(all(probe[k]==v for k,v in dict(width=w,height=h,pix_fmt="yuv420p10le",
            color_range="tv",color_transfer="smpte2084",codec_name="hevc").items()), str(probe))
        raw = out/f"{name}.yuv"
        _,row=run_timed(f"{name}.decode_ffmpeg", [ref.FFMPEG,"-nostdin","-v","error",
            "-threads",1,"-i",src,"-map","0:v:0","-frames:v",a.frames,
            "-pix_fmt","yuv420p10le","-f","rawvideo","-threads",1,raw])
        results.append(row)
        oracle_json=out/f"{name}.oracle.json"
        _,row=run_timed(f"{name}.oracle", [ref.VMAF,"-r",raw,"-d",raw,"-w",w,"-h",h,
            "-b",10,"-p","420","--no_prediction","--feature","cambi=cambi_eotf=pq",
            "--threads",a.threads,"--frame_cnt",a.frames,"--json","-o",oracle_json,"--quiet"])
        results.append(row)
        j = json.loads(oracle_json.read_text())
        key="cambi_ceot_pq"
        ref.check([f["frameNum"] for f in j["frames"]]==list(range(a.frames)),"oracle frame order")
        expected = ([f["metrics"][key] for f in j["frames"]],
                    [j["pooled_metrics"][key][k] for k in ref.POOLS])
        yhash=sha_luma(raw,w,h,a.frames)
        base=[a.pixvqa,"--metrics","cambi","--device",a.device,"--threads",a.threads,
              "-n",a.frames,"-v",1]
        rawcmd=[*base,"-t",raw,"-s",f"{w}x{h}","-f","420p:10","--cambi-eotf","pq"]
        cases=[("raw",rawcmd,{}),("swdec",[*base,"-t",src,"--decode","cpu"],{})]
        if a.device=="cpu":
            cases.insert(1,("raw_staged",rawcmd,{"PIXVQA_CAMBI_DIRECT_RAW":"0"}))
        else:
            cases.append(("nvdec",[*base,"-t",src,"--decode","gpu"],{}))
        for mode,cmd,extra in cases:
            # Verify decoder output sample-for-sample separately from timing.
            if mode in ("swdec","nvdec"):
                dump=out/f"{name}.{mode}.decoded.yuv"
                # NVDEC-resident scoring deliberately disallows a host dump.
                # Decode the identical compressed prefix with GPU decode and
                # CPU scoring for a separate, untimed sample-identity check.
                dump_cmd = list(cmd)
                if mode == "nvdec":
                    dump_cmd[dump_cmd.index("--device")+1] = "cpu"
                p,_=run_timed(f"{name}.{mode}.dump",dump_cmd,{"PIXVQA_DECODE_YUV":str(dump)})
                ref.check(sha_luma(dump,w,h,a.frames)==yhash,"decoded luma differs from oracle")
                ref.parity(f"{name} {mode} dump",p,expected,n=a.frames,eotf="pq")
                dump.unlink()
            p,row=run_timed(f"{name}.{mode}",cmd,extra)
            ref.check("eotf=pq" in p.stdout,"wrong eotf")
            if a.device=="gpu": ref.check("backend=cuda-native" in p.stdout,"GPU fallback")
            if mode=="nvdec":
                ref.check("CAMBI-PIPELINE: nvdec-resident" in p.stdout,"NVDEC overlap missing")
                ref.check(any("staging=0.000ms" in s for s in row["phases"]),"host staging in timed NVDEC")
            ref.parity(f"{name} {mode}",p,expected,n=a.frames,eotf="pq")
            row["luma_sha256"]=yhash
            results.append(row)
        if a.harness:
            # Already GPU-resident luma scoring (excludes the explicit H2D),
            # plus lifetime, non-mutation and asynchronous overwrite checks.
            p=ref.run([a.harness,raw,w,h,10,3,"pq"])
            (out/f"{name}.resident.log").write_text(p.stdout+p.stderr)
            import re
            got=[float(x) for x in re.findall(r"resident=([0-9.]+)",p.stdout)]
            ref.check(len(got)==3 and max(abs(x-y) for x,y in zip(got,expected[0][:3]))<=ref.TOL,
                      "resident oracle mismatch")
            ref.check("PASS pipeline:" in p.stdout,"missing pipeline lifetime checks")
            print(p.stdout)
        if a.resident_bench:
            import re
            ring=min(8,a.frames)
            p,row=run_timed(f"{name}.preloaded",[a.resident_bench,raw,w,h,ring,a.resident_iterations,"pq"])
            scores=[float(x) for x in re.findall(r"cambi=([0-9.]+)",p.stdout)]
            ref.check(len(scores)==a.resident_iterations,"resident score count")
            error=max(abs(x-expected[0][i%ring]) for i,x in enumerate(scores))
            ref.check(error<=ref.TOL,"preloaded resident oracle mismatch")
            line=next(l for l in p.stdout.splitlines() if l.startswith("resident frames="))
            row.update(fps=float(re.search(r" fps=([0-9.]+)",line)[1]),
                       phases=[line],frames=a.resident_iterations,max_error=error)
            results.append(row)
            print(f"PASS {name} preloaded max error {error:.9g}; {line}")
        raw.unlink()
    (out/"summary.json").write_text(json.dumps(dict(device=a.device,threads=a.threads,
        frames=a.frames,max_printed_error=ref.MAX_ERROR,results=results),indent=2)+"\n")
    print("PASS",out/"summary.json")

if __name__=="__main__":
    main()
