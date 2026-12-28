#!/usr/bin/env python3
"""Reporting regression: windows must not change the underlying metric pass."""
from __future__ import annotations

import math
import os
import queue
import threading
import time
import re
import subprocess
import tempfile
from pathlib import Path

import test_cambi_numeric as ref
import test_cambi_live as live
import test_learned_metrics_cli as learned

WIN = re.compile(r'^\[ WINDOW metric:(\S+) frames:(\d+)-(\d+) partial:(\d+) basis:(\S+) samples:(\d+) (.*?) \]$', re.M)


def fields(line):
    return dict(word.split(":", 1) for word in line.split())


def rows(text, metric):
    return [(int(a), int(b), int(partial), basis, int(n), fields(stats))
            for name, a, b, partial, basis, n, stats in WIN.findall(text) if name == metric]


def close(a, b, tolerance=1.1e-6):
    assert math.isclose(float(a), b, abs_tol=tolerance, rel_tol=0), (a, b)


def validate_rows(text, metric, values, width):
    windows = rows(text, metric)
    expected = [(i, min(i + width, len(values)) - 1) for i in range(0, len(values), width)]
    assert [(a, b) for a, b, *_ in windows] == expected, (metric, windows)
    for a, b, partial, basis, n, stats in windows:
        v = values[a:b + 1]
        assert n == len(v) and partial == (len(v) != width) and basis == "frame-score"
        close(stats["mean"], sum(v) / len(v))
        close(stats["min"], min(v))
        close(stats["max"], max(v))
        for q in (50, 95, 99):
            close(stats[f"p{q}"], ref.quantile_type7(sorted(v), q / 100))
        if "qcs" in stats:
            lo, hi = map(float, stats["qcs-range"].strip("[]").split(","))
            close(stats["qcs"], 100 * sum(max(0, min(1, (x-lo)/(hi-lo))) for x in v) / n)


def without_windows(text):
    return ([line for line in text.splitlines() if re.match(r"^\d+\s*:", line)],
            re.findall(r"^\[ (?:PSNR|MSE|SSIM|MS-SSIM|XPSNR|PU21-[^ ]+|VMAF|CAMBI(?:-Q|-Severity)?|[^ ]+-QCS) .*?\]$", text.split("Summary:")[-1], re.M))


def native_cases(tmp):
    smooth, banded = tmp / "smooth.yuv", tmp / "banded.yuv"
    ref.write_gradient(smooth)
    ref.write_gradient(banded, step=4)
    args = [*ref.args(banded), "-r", smooth, "--hdr-transfer", "sdr", "--fps", "25",
            "--model", ref.ROOT / "model/vmaf_v1.0.16_3d0h.json", "--qcs"]
    metrics = "psnr,xpsnr,ssim,msssim,vmaf,cambi"
    os.environ["PIXVQA_QCS_TRACE"] = "1"
    base = ref.pix(args, metrics=metrics)
    assert "[ WINDOW " not in base.stdout and "CAMBI-Window" not in base.stdout
    for width in (1, 2, 4):
        run = ref.pix(args, metrics=metrics, extra=("--window-frames", width))
        assert without_windows(base.stdout) == without_windows(run.stdout), "frame/clip score changed"
        assert re.findall(r"qcs_sample .*", base.stderr) == re.findall(r"qcs_sample .*", run.stderr)
        for key, name in (("psnr", "PSNR"), ("xpsnr", "XPSNR"), ("ssim", "SSIM"),
                          ("msssim", "MS-SSIM"), ("vmaf", "VMAF")):
            vals = [float(x) for x in re.findall(r"^qcs_sample "+key+r" (\S+)$", base.stderr, re.M)]
            assert len(vals) == 3, (key, base.stderr)
            validate_rows(run.stdout, name, vals, width)
        bins = re.findall(r"\[ CAMBI-Window frames:(\d+)-(\d+) partial:(\d+) \]", run.stdout)
        assert bins == [(str(i), str(min(3, i+width)-1), str(int(3-i<width)))
                        for i in range(0, 3, width)]
    # Finite standalone must retain exactly the same per-frame and clip
    # summaries, for both EOTFs, at both verbosity levels and a partial tail.
    for eotf in ("bt1886", "pq"):
        for verbosity in (0, 1):
            pure_args = ref.args(banded)
            base_c = ref.pix(pure_args, threads=2, verbosity=verbosity, extra=("--cambi-eotf", eotf))
            for width in (1, 2, 4):
                run_c = ref.pix(pure_args, threads=2, verbosity=verbosity,
                                extra=("--cambi-eotf", eotf, "--window-frames", width))
                assert "Summary:" in run_c.stdout and "CAMBI-STREAM:" not in run_c.stdout
                assert len(without_windows(base_c.stdout)[1]) == 3
                assert without_windows(base_c.stdout) == without_windows(run_c.stdout), (eotf, verbosity, width)
                assert len(re.findall(r"^\[ CAMBI-Window ", run_c.stdout, re.M)) == (3 + width - 1) // width
    # Check mixed CAMBI windows against the standalone finite-file path.
    mix = ref.pix(args, metrics=metrics, extra=("--window-frames", 2, "-v", 0))
    pure = ref.pix(ref.args(banded), extra=("--window-frames", 2, "-v", 0))
    blocks = lambda text: re.findall(r"\[ CAMBI-Window[^\n]*\n(?:\[ CAMBI[^\n]*\n){3}", text)
    assert len(blocks(pure.stdout)) == 2
    assert blocks(mix.stdout) == blocks(pure.stdout), (blocks(mix.stdout), blocks(pure.stdout))
    for value in ("0", "-1", "3001", "4294967297", "2.5"):
        ref.reject(ref.args(banded), ("--window-frames", value), "window-frames")
    ref.reject(ref.args(banded), ("--window-frames", "2", "--cambi-window-frames", "2"), "use only one")
    # PU21 uses the same full-frame reporting path for both transfer functions.
    pu_args = [*ref.args(banded), "-r", smooth, "--hdr-transfer", "pq",
               "--hdr-primaries", "bt2020", "--hdr-matrix", "bt2020nc",
               "--hdr-range", "limited", "--fps", "25", "--qcs"]
    pu_metrics = "pu21-psnr,pu21-ssim,pu21-msssim"
    pu_base = ref.pix(pu_args, metrics=pu_metrics)
    pu_run = ref.pix(pu_args, metrics=pu_metrics, extra=("--window-frames", 2))
    assert without_windows(pu_base.stdout) == without_windows(pu_run.stdout)
    for key, label in (("pu21-psnr", "PU21-PSNR"), ("pu21-ssim", "PU21-SSIM"),
                       ("pu21-msssim", "PU21-MS-SSIM")):
        vals = [float(x) for x in re.findall(r"^qcs_sample "+key+r" (\S+)$", pu_base.stderr, re.M)]
        assert len(vals) == 3, (key, pu_base.stderr)
        validate_rows(pu_run.stdout, label, vals, 2)
    os.environ.pop("PIXVQA_QCS_TRACE", None)
    print("PASS native/VMAF/CAMBI windows, QCS, preserved frame and clip scores, invalid CLI, verbosity")


def learned_cases(tmp):
    s = learned.Suite(tmp)
    args = ["--metrics", "cvqa-hdr-nr", "-t", str(s.dist_mp4), *s.nr()]
    run = s.run([*args, "--window-frames", "25"])
    assert run.returncode == 0, (run.stdout, run.stderr)
    r = rows(run.stdout, "CVQA-HDR-NR")
    assert [(a,b,p,n) for a,b,p,_,n,_ in r] == [(0,24,0,0),(25,49,0,1),
               (50,74,0,0),(75,99,0,1),(100,119,1,0)], r
    assert all(basis == "sampled-frame-quality" for *_, basis, n, stats in r)
    assert r[0][-1]["mean"] == "N/A" and r[4][-1]["mean"] == "N/A"
    close(r[1][-1]["mean"], 7.3)
    close(r[3][-1]["mean"], 7.5)
    assert learned.NR_SCORE in run.stdout
    assert "--verify-decoded-frames" in s.backend_args("cvqa-hdr-nr")
    for env, reason in (({"MOCK_NR_PADDED":"1"}, "padded-or-unverified-samples"),
                        ({"MOCK_NR_PARITY":"0"}, "pooled-parity-mismatch"),
                        ({"MOCK_NR_DECODED":"60"}, "invalid-sample-provenance")):
        fail = s.run([*args, "--window-frames", "25"], **env)
        assert f"reason:{reason}" in fail.stdout and not rows(fail.stdout,"CVQA-HDR-NR"), fail.stdout
    run = s.run(["--metrics", "cvvdp", "-r", str(s.ref_mkv), "-t", str(s.dist_mkv),
                 *s.cvvdp(), "--window-frames", "2"])
    assert run.returncode == 0 and "--temporal" in s.backend_args("cvvdp"), (run.stdout,run.stderr)
    r = rows(run.stdout,"CVVDP")
    assert len(r)==1 and r[0][3] == "per-frame-jod-equivalent"
    close(r[0][-1]["mean"], (9.6+8.25)/2)
    # A successful clip evaluation is still successful if temporal export or
    # derivation fails. No invented windows or QCS; keep the exact JOD.
    for reason in ("missing-features", "temporal-export-failed", "temporal-derivation-failed"):
        for metrics, pair in (("cvvdp", ["-r", str(s.ref_mkv), "-t", str(s.dist_mkv)]),
                              ("psnr,cvvdp", s.raw_pair())):
            run = s.run(["--metrics", metrics, *pair, *s.cvvdp(), "--window-frames", "2", "--qcs"],
                        MOCK_CVVDP_TEMPORAL_STATUS=reason)
            assert run.returncode == 0, (run.stdout, run.stderr)
            assert "[ CVVDP jod:" + learned.CVVDP_JOD in run.stdout
            assert "[ WINDOW metric:CVVDP status:unavailable reason:" + reason + " ]" in run.stdout
            assert "[ CVVDP-QCS value:unavailable range:[0,10] reason:" + reason + " ]" in run.stdout
            assert not rows(run.stdout, "CVVDP")
    for metric, label, flags in (("simplevqa","SimpleVQA",s.sv()), ("hdr-chipqa","HDR-ChipQA",s.hc())):
        target = s.dist_mp4 if metric == "simplevqa" else s.test
        raw = [] if metric == "simplevqa" else ["-s","16x16","-f","420p:10","--fps","60","--hdr-transfer","pq"]
        run = s.run(["--metrics",metric,"-t",str(target),*flags,*raw,"--window-frames","25"])
        assert run.returncode == 0 and f"metric:{label} status:unavailable reason:pooled-only" in run.stdout, (run.stdout,run.stderr)
    print("PASS learned windows with true frame indices, empty/partial windows, validity guards, pooled-only status")


def native_fifo(tmp):
    # The distorted input stays open after two frames. A complete window must
    # be delivered before any third frame or EOF; then verify the partial tail.
    fifo = tmp / "stream.yuv"
    os.mkfifo(fifo)
    reference = tmp / "reference.yuv"
    frame = bytes([64]) * (16 * 16) + bytes([128]) * (16 * 16 // 2)
    reference.write_bytes(frame * 3)
    command = [str(ref.PIX), "--metrics", "psnr", "--device", "cpu", "--threads", "1",
               "-r", str(reference), "-t", str(fifo), "-s", "16x16", "-f", "420p:8",
               "--window-frames", "2", "-v", "1"]
    with tempfile.TemporaryFile(mode="w+t") as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
        out = queue.Queue()
        def read():
            for line in proc.stdout:
                out.put(line)
            out.put(None)
        threading.Thread(target=read, daemon=True).start()
        fd = None
        try:
            deadline = time.monotonic() + 15
            while fd is None:
                assert proc.poll() is None and time.monotonic() < deadline
                try:
                    fd = os.open(fifo, os.O_NONBLOCK | os.O_WRONLY)
                except OSError:
                    time.sleep(.02)
            def expect(pattern):
                deadline = time.monotonic() + 15
                while True:
                    line = out.get(timeout=max(.001, deadline - time.monotonic()))
                    assert line is not None and time.monotonic() < deadline, pattern
                    if re.search(pattern, line):
                        return line
            assert os.write(fd, frame) == len(frame)
            expect(r"^0\s*:")
            assert os.write(fd, frame) == len(frame)
            expect(r"^1\s*:")
            record = expect(r"WINDOW metric:PSNR frames:0-1 partial:0")
            assert "samples:2" in record and "mean:inf" in record, record
            assert proc.poll() is None
            assert os.write(fd, frame) == len(frame)
            os.close(fd)
            fd = None
            expect(r"WINDOW metric:PSNR frames:2-2 partial:1")
            assert proc.wait(timeout=15) == 0
        finally:
            if fd is not None:
                os.close(fd)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    print("PASS native FIFO before EOF and perfect-score infinity")


def cambi_group_cases(tmp):
    """The SDR/PQ groups use standalone CAMBI on the same target frames."""
    s = learned.Suite(tmp)
    assert learned.FFMPEG, "CAMBI group regression requires the fixture encoder"
    binary = ref.PIX
    for group, eotf, trc, prim, matrix in (
            ("sdr", "bt1886", "bt709", "bt709", "bt709"),
            ("pq", "pq", "smpte2084", "bt2020", "bt2020nc")):
        video = tmp / f"group-{group}.mp4"
        subprocess.run([learned.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=1920x1080:rate=25", "-frames:v", "1",
                        "-c:v", "libx264", "-threads", "1", "-qp", "28",
                        "-pix_fmt", "yuv420p10le", "-color_range", "tv",
                        "-color_trc", trc, "-color_primaries", prim, "-colorspace", matrix,
                        str(video)], check=True, capture_output=True)
        args = ["-t", str(video), "--device", "cpu", "--decode", "cpu", "--threads", "1"]
        # Standalone oracle uses the declared EOTF even if an encoder omits
        # transfer tags. PQ group itself must select PQ without this override.
        pure = s.run(["--metrics", "cambi", "--cambi-eotf", group, *args], binary=binary)
        group_flags = ["--hdr-transfer", "sdr"] if group == "sdr" else []
        grouped = s.run(["--metrics", group, "-r", str(video), *args, *group_flags], binary=binary)
        assert pure.returncode == grouped.returncode == 0, (pure.stderr, grouped.stderr)
        assert f"eotf={eotf}" in pure.stdout and f"eotf={eotf}" in grouped.stdout, (pure.stdout, grouped.stdout)
        ref.parse(pure, n=1, eotf=eotf)
        ref.parse(grouped, n=1, eotf=eotf)
        cambi = lambda text: re.findall(r"\[ CAMBI(?:[-:]| )[^\]\n]*\]", text)
        assert cambi(pure.stdout) == cambi(grouped.stdout)
        other = "pq" if group == "sdr" else "sdr"
        bad = s.run(["--metrics", group, "--cambi-eotf", other, "-r", str(video), *args],
                    binary=binary)
        assert bad.returncode == 2 and "explicit CAMBI transfer conflicts" in bad.stderr
        bad = s.run(["--metrics", other, "-r", str(video), *args, *group_flags], binary=binary)
        assert bad.returncode == 2, bad.stdout
        print(f"PASS group {group}: CAMBI frame and pooled scores match standalone {eotf}")
    bad = s.run(["--metrics", "hlg,cambi", "-r", str(video), *args], binary=binary)
    assert bad.returncode == 2 and "excludes cambi" in bad.stderr
    help_text = s.run(["--help"], binary=binary).stdout
    advanced = s.run(["--help-advanced"], binary=binary).stdout
    assert "--window-frames" in help_text and "--metrics cambi -t" in help_text
    assert "--cambi-window-frames" not in help_text + advanced
    print("PASS HLG exclusion and public common-window option")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        native_cases(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        cambi_group_cases(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        learned_cases(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        native_fifo(Path(tmp))
    for eotf in ("bt1886", "pq"):
        with tempfile.TemporaryDirectory() as tmp:
            live.test_live(Path(tmp), eotf, "--window-frames")
    print("WINDOW REPORTING PASS")


if __name__ == "__main__":
    main()
