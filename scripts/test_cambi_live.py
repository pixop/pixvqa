#!/usr/bin/env python3
"""Deterministic pre-EOF CAMBI regression: pinned oracle, windows, bounded FIFO."""
from __future__ import annotations
import os
import queue
import re
import select
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import test_cambi_numeric as ref

WINDOW_RE = re.compile(r"\[ CAMBI-Window frames:(\d+)-(\d+) partial:(\d+) \]")
WINDOW = 2
TOTAL = 49
FRAME_BYTES = ref.W * ref.H * 3

def check_window(lines, scores, pools, eotf):
    text = "\n".join(lines)
    _, actual = ref.parse(SimpleNamespace(stdout=text), len(scores), False, scores, eotf=eotf)
    ref.check(max(abs(a-b) for a,b in zip(actual,pools)) <= ref.TOL,
              f"window pool mismatch: {actual} vs {pools}")
    if eotf == "pq": return
    s = ref.SEV_SUM_RE.search(text)
    levels = [ref.severity_ordinal(v) for v in scores]
    for i in range(5):
        count = levels.count(i)
        ref.check(int(s.group(7+2*i)) == count, "severity count")
        ref.check(abs(float(s.group(8+2*i))-100*count/len(levels)) <= .051, "severity percent")

def rss_kb(pid):
    if sys.platform == "darwin":
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]))
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise AssertionError("RSS not available")

def test_live(tmp, eotf="bt1886", window_flag="--cambi-window-frames"):
    print(f"Live mode: {eotf}")
    frame_re = ref.PQ_FRAME_RE if eotf == "pq" else ref.FRAME_RE
    sev_pattern = r"\[ CAMBI-Severity N/A" if eotf == "pq" else r"\[ CAMBI-Severity mean:"
    raw = tmp / "three.yuv"
    ref.write_gradient(raw, step=4)
    scores, _ = ref.oracle(raw, eotf=eotf)
    ref.check(len(set(scores)) == 3 and min(scores) > 0, "nonuniform banded fixture")
    data = raw.read_bytes()
    frames = [data[i*FRAME_BYTES:(i+1)*FRAME_BYTES] for i in range(3)]
    # Use the same pinned CLI on each possible two-frame window and partial.
    expected = {}
    for n in (1, 2):
        for i in range(3):
            part = tmp / f"window-{i}-{n}.yuv"
            part.write_bytes(b"".join(frames[(i+j)%3] for j in range(n)))
            expected[i,n] = ref.oracle(part, n=n, eotf=eotf)
    fifo = tmp / "live.yuv"; os.mkfifo(fifo)
    device = os.environ.get("PIXVQA_CAMBI_TEST_DEVICE", "cpu")
    ref.check(device in ("cpu", "gpu"), "invalid test device")
    command = [str(ref.PIX), "--metrics", "cambi", "--device", device, "--threads", "1",
               "--cambi-eotf", eotf, window_flag, str(WINDOW), "-v", "1", *map(str,ref.args(fifo))]
    with tempfile.TemporaryFile(mode="w+t") as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
        lines = queue.Queue()
        def reader():
            for line in proc.stdout: lines.put(line.rstrip())
            lines.put(None)
        threading.Thread(target=reader, daemon=True).start()
        def expect(pattern):
            deadline = time.monotonic()+15
            while True:
                line = lines.get(timeout=max(.001,deadline-time.monotonic()))
                ref.check(line is not None, f"unexpected EOF: {pattern}")
                if re.search(pattern,line): return line
                ref.check(time.monotonic()<deadline, f"timeout: {pattern}")
        fd = None
        try:
            deadline = time.monotonic()+15
            while True:
                try: fd = os.open(fifo, os.O_WRONLY|os.O_NONBLOCK); break
                except OSError:
                    ref.check(proc.poll() is None and time.monotonic()<deadline, "FIFO open timeout")
                    time.sleep(.02)
            def write_frame(data):
                view = memoryview(data)
                deadline = time.monotonic()+15
                while view:
                    ref.check(time.monotonic()<deadline, "FIFO write timeout")
                    if not select.select([], [fd], [], .1)[1]: continue
                    try: view = view[os.write(fd,view):]
                    except BlockingIOError: pass
            if device == "gpu": expect(r"backend=cuda-native")
            rss = []
            for i in range(TOTAL):
                write_frame(frames[i%3])
                line = expect(r"^\s*"+str(i)+r"\s*:\s*\[ CAMBI:")
                row = frame_re.search(line)
                ref.check(row is not None, f"malformed frame: {line}")
                _, c, q, *severity = row.groups()
                ref.check(abs(float(c)-scores[i%3])<=ref.TOL, "frame oracle parity")
                ref.check(abs(float(c)+float(q))<=ref.TOL, "CAMBI-Q sign")
                if eotf != "pq":
                    sev, label = severity
                    level = ref.severity_ordinal(float(c))
                    ref.check(int(sev)==level and label==ref.SEV_LABELS[level], "severity")
                ref.check(proc.poll() is None, "end-of-stream before producer closed")
                if i == 0: print("PASS first frame before second frame or EOF")
                if i%2==1:
                    lo=i-1
                    expect(rf"CAMBI-Window frames:{lo}-{i} partial:0")
                    summaries=[expect(r"\[ CAMBI mean:"),expect(r"\[ CAMBI-Q mean:"),
                               expect(sev_pattern)]
                    check_window(summaries,*expected[lo%3,2],eotf)
                    rss.append(rss_kb(proc.pid))
                    if i==1: print("PASS complete window before next frame or EOF")
            os.close(fd); fd=None
            expect(rf"CAMBI-Window frames:{TOTAL-1}-{TOTAL-1} partial:1")
            check_window([expect(r"\[ CAMBI mean:"),expect(r"\[ CAMBI-Q mean:"),
                          expect(sev_pattern)],*expected[(TOTAL-1)%3,1],eotf)
            ref.check(proc.wait(timeout=15)==0,"live process exit")
            tail=[]
            while True:
                line=lines.get(timeout=5)
                if line is None: break
                tail.append(line)
            ref.check(not any("[ CAMBI mean:" in s or "[ CAMBI:" in s for s in tail),
                      "duplicate summary/frame at EOF")
            # Ignore allocator warmup, then test for gross growth over 20 windows.
            growth=max(rss[4:])-min(rss[4:])
            ref.check(growth<32*1024, f"RSS growth: {growth} KiB")
            print(f"PASS {TOTAL} frames, {len(rss)} complete windows, partial at EOF, oracle parity; steady RSS span {growth} KiB")
        finally:
            if fd is not None: os.close(fd)
            if proc.poll() is None: proc.kill(); proc.wait()
    # Ordinary files retain the batch workflow, and also accept window mode.
    file_cmd = [ref.PIX, "--metrics", "cambi", "--device", device, "--threads", 1,
                "--cambi-eotf", eotf, "-v", 1, *ref.args(raw)]
    result=ref.run([*file_cmd,window_flag,2])
    if device == "gpu":
        ref.check("backend=cuda-native" in result.stdout, "CUDA backend not used")
    ref.check([int(v[0]) for v in frame_re.findall(result.stdout)]==[0,1,2],"file frame indices")
    ref.check(WINDOW_RE.findall(result.stdout)==[("0","1","0"),("2","2","1")],"file windows")
    if window_flag == "--window-frames":
        baseline=ref.run(file_cmd)
        ref.check("Summary:" in result.stdout and "CAMBI-STREAM:" not in result.stdout,"finite batch mode")
        ref.check(frame_re.findall(result.stdout)==frame_re.findall(baseline.stdout),"finite frame parity")
        summary=lambda p: p.stdout.split("Summary:")[1].split("Total frames:")[0]
        ref.check(summary(result)==summary(baseline),"finite file canonical clip parity")
    else:
        ref.check("CAMBI-STREAM:" in result.stdout and "Summary:" not in result.stdout,"explicit live mode")
    print("PASS regular-file window mode")
    for bad in ("0","-1","3001","4294967297"):
        ref.reject(ref.args(raw), ("--cambi-window-frames",bad), "window-frames")
    ref.reject([*ref.args(raw),"-r",raw],("--cambi-window-frames","2"),"cambi only",metrics="psnr,cambi")

def main():
    ref.check(ref.PIX.is_file() and ref.VMAF.is_file(),"missing PixVQA or pinned CLI")
    for eotf in ("bt1886","pq"):
        with tempfile.TemporaryDirectory() as tmp: test_live(Path(tmp),eotf)
    print("CAMBI live regression PASS")

if __name__ == "__main__":
    main()
