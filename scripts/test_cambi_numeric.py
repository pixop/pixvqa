#!/usr/bin/env python3
"""Independent pinned libvmaf CLI oracle for standalone no-reference CAMBI."""
from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIX = Path(os.environ.get("PIXVQA_BIN", ROOT / "build/swdec/pixvqa"))
VMAF = Path(os.environ.get("VMAF_CLI") or
            Path(os.environ.get("LIBVMAF_PREFIX") or ROOT / "deps/libvmaf-74f930d") / "bin/vmaf")
FFMPEG = os.environ.get("PIXVQA_TEST_FFMPEG") or os.environ.get("FFMPEG", "ffmpeg")
W, H = 960, 540
N = 3
TOL = 1e-6  # Both tools print six fractional digits.
POOLS = ("mean", "harmonic_mean", "min", "max")
RANGES = ((128, 320), (128, 640), (320, 640))
MAX_ERROR = 0.0
SEV_LABELS = ("Negligible", "Low", "Moderate", "High", "Very-high")
SEV_THRESHOLDS = (0, 1, 5, 10, 20)


def run(cmd, ok=True):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=90)
    if ok and p.returncode:
        raise AssertionError(f"{cmd}\n{p.stdout}\n{p.stderr}")
    return p


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def severity_ordinal(score: float) -> int:
    for level in range(len(SEV_THRESHOLDS) - 1, -1, -1):
        if score >= SEV_THRESHOLDS[level]:
            return level
    return 0


def quantile_type7(sorted_vals: list[float], prob: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    prob = min(1.0, max(0.0, prob))
    if prob == 0.0:
        return sorted_vals[0]
    if prob == 1.0:
        return sorted_vals[-1]
    h = (n - 1) * prob
    j = int(math.floor(h))
    gamma = h - j
    return (1.0 - gamma) * sorted_vals[j] + gamma * sorted_vals[j + 1]


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def write_gradient(path, bits=10, chroma="420", step=1):
    """Same ramp before/after quantization; vary range across frames."""
    cw = W if chroma == "444" else W // 2
    ch = H // 2 if chroma == "420" else H
    def pack(vals):
        return bytes(vals) if bits == 8 else struct.pack("<" + "H" * len(vals), *vals)
    with path.open("wb") as f:
        for lo, hi in RANGES:
            if bits == 8:
                lo, hi = lo // 4, hi // 4
            row = [round(lo + (hi - lo) * x / (W - 1)) for x in range(W)]
            row = [lo + (x - lo) // step * step for x in row]
            uv = pack([1 << (bits - 1)]) * (cw * ch)
            f.write(pack(row) * H + uv + uv)


def oracle(path, bits=10, chroma="420", n=N, threads=1, eotf="bt1886", width=None, height=None):
    name = "cambi_ceot_pq" if eotf == "pq" else "cambi"
    feature = "cambi=cambi_eotf=pq" if eotf == "pq" else "cambi"
    output = path.with_suffix(".oracle.json")
    run([VMAF, "-r", path, "-d", path, "-w", width or W, "-h", height or H, "-p", chroma,
         "-b", bits, "--no_prediction", "--feature", feature, "--threads", threads,
         "--frame_cnt", n, "--json", "-o", output, "--quiet"])
    data = json.loads(output.read_text())
    check([f["frameNum"] for f in data["frames"]] == list(range(n)), "oracle frame indices")
    check(set(data["pooled_metrics"]) == {name}, "unexpected oracle feature")
    return ([f["metrics"][name] for f in data["frames"]],
            [data["pooled_metrics"][name][k] for k in POOLS])


def args(path, bits=10, chroma="420"):
    return ["-t", path, "-s", f"{W}x{H}", "-f", f"{chroma}p:{bits}"]


def pix(path_args, metrics="cambi", threads=1, n=None, verbosity=1, extra=()):
    cmd = [PIX, "--metrics", metrics, "--threads", threads, "--device", "cpu",
           "-v", verbosity, *extra, *path_args]
    if n is not None:
        cmd += ["-n", n]
    return run(cmd)


FRAME_RE = re.compile(
    r"(?m)^\s*(\d+)\s*:.*?\[ CAMBI:([0-9.]+) CAMBI-Q:([+-]?[0-9.]+) Severity:(\d+) \(([^)]+)\) \]"
)
PQ_FRAME_RE = re.compile(r"(?m)^\s*(\d+)\s*:.*?\[ CAMBI:([0-9.]+) CAMBI-Q:([+-]?[0-9.]+) Severity:N/A \]")
PQ_SEVERITY = "[ CAMBI-Severity N/A (HDR-PQ not calibrated) ]"
CAMBI_SUM_RE = re.compile(
    r"\[ CAMBI mean:([0-9.]+) harmonic:([0-9.]+) min:([0-9.]+) max:([0-9.]+) "
    r"p50:([0-9.]+) p95:([0-9.]+) p99:([0-9.]+) frames:(\d+) \]"
)
CAMBI_Q_SUM_RE = re.compile(
    r"\[ CAMBI-Q mean:([+-]?[0-9.]+) harmonic:N/A min:([+-]?[0-9.]+) max:([+-]?[0-9.]+) "
    r"p50:([+-]?[0-9.]+) p95:([+-]?[0-9.]+) p99:([+-]?[0-9.]+) frames:(\d+) \]"
)
SEV_SUM_RE = re.compile(
    r"\[ CAMBI-Severity mean:([0-9.]+) label:\(([^)]+)\) min:(\d+) \(([^)]+)\) max:(\d+) \(([^)]+)\) "
    r"negligible:(\d+)\(([0-9.]+)%\) low:(\d+)\(([0-9.]+)%\) moderate:(\d+)\(([0-9.]+)%\) "
    r"high:(\d+)\(([0-9.]+)%\) very-high:(\d+)\(([0-9.]+)%\) \]"
)


def parse(p, n=N, per_frame=True, frame_scores: list[float] | None = None, eotf="bt1886"):
    pq = eotf == "pq"
    rows = [(*r, "", "") for r in PQ_FRAME_RE.findall(p.stdout)] if pq else FRAME_RE.findall(p.stdout)
    check([int(i) for i, *_ in rows] == (list(range(n)) if per_frame else []),
          f"wrong CAMBI frame indices: {p.stdout}")
    m = CAMBI_SUM_RE.search(p.stdout)
    check(m and int(m.group(8)) == n, f"wrong CAMBI summary/count: {p.stdout}")
    qm = CAMBI_Q_SUM_RE.search(p.stdout)
    check(qm and int(qm.group(7)) == n, f"missing CAMBI-Q summary: {p.stdout}")
    if pq:
        check(PQ_SEVERITY in p.stdout and not SEV_SUM_RE.search(p.stdout) and not FRAME_RE.search(p.stdout), "PQ must not report SDR severity")
    else:
        check(SEV_SUM_RE.search(p.stdout), f"missing CAMBI-Severity summary: {p.stdout}")
    check("CAMBI-QCS" not in p.stdout, "CAMBI must not contribute QCS")
    scores = [float(v) for _, v, *_ in rows]
    if not per_frame:
        check(not scores, "summary-only run must not print per-frame CAMBI lines")
        scores = list(frame_scores or [])
    pools = [float(v) for v in m.groups()[:7]]
    q_scores = [-s for s in scores]
    q_pools = [float(v) for v in qm.groups()[:6]]
    check(all(math.isfinite(v) and v >= 0 for v in scores + pools[:2] + pools[3:]), "invalid score")
    if per_frame:
        for c, q, sev_s, label in ((r[1], r[2], r[3], r[4]) for r in rows):
            c = float(c)
            qv = float(q)
            check(abs(qv + c) <= TOL and not (qv == 0 and q.startswith("-")), "CAMBI-Q must be -CAMBI, with unsigned zero")
            if not pq:
                sev = int(sev_s)
                check(label == SEV_LABELS[sev], f"severity label mismatch {c} {sev} {label}")
                check(sev == severity_ordinal(c), f"severity ordinal mismatch {c}")
    if scores:
        sorted_scores = sorted(scores)
        check(abs(pools[4] - quantile_type7(sorted_scores, 0.5)) <= TOL, "CAMBI p50 mismatch")
        check(abs(pools[5] - quantile_type7(sorted_scores, 0.95)) <= TOL, "CAMBI p95 mismatch")
        check(abs(pools[6] - quantile_type7(sorted_scores, 0.99)) <= TOL, "CAMBI p99 mismatch")
        sorted_q = sorted(q_scores)
        check(abs(q_pools[3] - quantile_type7(sorted_q, 0.5)) <= TOL, "CAMBI-Q p50 mismatch")
        check(abs(q_pools[4] - quantile_type7(sorted_q, 0.95)) <= TOL, "CAMBI-Q p95 mismatch")
        check(abs(q_pools[5] - quantile_type7(sorted_q, 0.99)) <= TOL, "CAMBI-Q p99 mismatch")
        check(abs(q_pools[0] - sum(q_scores) / len(q_scores)) <= TOL, "CAMBI-Q mean mismatch")
        check(abs(q_pools[1] - min(q_scores)) <= TOL and abs(q_pools[2] - max(q_scores)) <= TOL,
              "CAMBI-Q min/max mismatch")
        if pq:
            return scores, pools[:4]
        sm = SEV_SUM_RE.search(p.stdout)
        mean_ord = float(sm.group(1))
        levels = [severity_ordinal(s) for s in scores]
        check(abs(mean_ord - sum(levels) / len(levels)) <= 1e-3, "severity mean mismatch")
        check(sm.group(2) == SEV_LABELS[round_half_up(sum(levels)/len(levels))], "severity rounded label mismatch")
        min_ord, max_ord = int(sm.group(3)), int(sm.group(5))
        check(sm.group(4) == SEV_LABELS[min_ord], "severity min label mismatch")
        check(sm.group(6) == SEV_LABELS[max_ord], "severity max label mismatch")
        check(min_ord == min(levels) and max_ord == max(levels), "severity min/max ordinal mismatch")
        for i in range(5):
            count = levels.count(i)
            check(int(sm.group(7+2*i)) == count, "severity count mismatch")
            check(abs(float(sm.group(8+2*i))-100*count/len(levels)) <= .051, "severity percent mismatch")
    return scores, pools[:4]


def parity(label, p, expected, n=N, per_frame=True, eotf="bt1886"):
    global MAX_ERROR
    a, b = parse(p, n, per_frame, frame_scores=expected[0] if not per_frame else None, eotf=eotf)
    x, y = expected
    left = a + b if per_frame else b
    right = x + y if per_frame else y
    diffs = [abs(v - w) for v, w in zip(left, right)]
    check(max(diffs) <= TOL, f"{label}: {a, b} != {x, y}")
    MAX_ERROR = max(MAX_ERROR, max(diffs))
    print(f"PASS {label}: frames={a}, pools={dict(zip(POOLS, b))}, max_error={max(diffs):.9g}")
    return a, b


def reject(path_args, extra, needle, metrics="cambi"):
    p = run([PIX, "--metrics", metrics, "--device", "cpu", "--threads", "1",
             "-v", "1", *extra, *path_args], ok=False)
    check(p.returncode > 0 and needle.lower() in (p.stderr + p.stdout).lower(),
          f"expected rejection ({needle}): {p.returncode}\n{p.stdout}\n{p.stderr}")
    check("[ CAMBI:" not in p.stdout and "[ CAMBI mean:" not in p.stdout,
          "rejected run emitted CAMBI scores")
    print(f"PASS rejected {needle}")


def vmaf_lines(p):
    return re.findall(r"\[ VMAF(?:-QCS)?[ :][^\]]+\]", p.stdout)


def test_constant_fixture(tmp: Path):
    """Uniform frame: zero CAMBI and Negligible severity everywhere."""
    flat = tmp / "flat.yuv"
    cw, ch = W // 2, H // 2
    row = struct.pack("<" + "H" * W, *([512] * W))
    uv = struct.pack("<" + "H" * (cw * ch), *([512] * (cw * ch)))
    frame = row * H + uv + uv
    flat.write_bytes(frame * N)
    p = pix(args(flat))
    scores, _ = parse(p)
    check(all(abs(s) <= TOL for s in scores), f"expected zero CAMBI scores {scores}")
    sm = SEV_SUM_RE.search(p.stdout)
    check(sm.group(2) == "Negligible" and int(sm.group(3)) == 0 and int(sm.group(7)) == N,
          "flat severity distribution")
    print("PASS constant-zero fixture")


def test_nonuniform_frames(tmp: Path):
    smooth = tmp / "mix_smooth.yuv"
    banded = tmp / "mix_banded.yuv"
    write_gradient(smooth, step=1)
    write_gradient(banded, step=8)
    mixed = tmp / "mixed.yuv"
    with mixed.open("wb") as out, smooth.open("rb") as a, banded.open("rb") as b:
        out.write(a.read(W * H * 3 * 2))
        out.write(b.read(W * H * 3 * 2))
        out.write(a.read(W * H * 3 * 2))
    p = pix(args(mixed), n=3)
    scores, _ = parse(p, n=3)
    check(len({severity_ordinal(s) for s in scores}) >= 2, "nonuniform severity levels expected")
    check(scores[1] >= scores[0] or scores[1] >= scores[2], "banded middle raised CAMBI")
    print(f"PASS nonuniform frames severity mix {scores}")


def main():
    check(PIX.is_file() and VMAF.is_file(), "missing PixVQA or pinned vmaf CLI")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        smooth, banded = d / "smooth.yuv", d / "banded.yuv"
        write_gradient(smooth)
        write_gradient(banded, step=4)
        scores = {}
        for label, path in (("smooth", smooth), ("banded", banded)):
            expected = oracle(path)
            p = pix(args(path))
            check(not vmaf_lines(p) and "reference/test lengths differ" not in p.stderr,
                  "standalone CAMBI emitted VMAF or a reference-length warning")
            scores[label] = parity(label, p, expected)
        check(all(b > a for a, b in zip(scores["smooth"][0], scores["banded"][0])),
              "banding did not increase every frame's CAMBI")
        check(scores["banded"][1][0] > scores["smooth"][1][0], "banding mean ordering")
        for bits, chroma in ((8, "420"), (10, "422"), (10, "444")):
            path = d / f"gradient_{bits}_{chroma}.yuv"
            write_gradient(path, bits, chroma)
            parity(f"{bits}b {chroma}", pix(args(path, bits, chroma)), oracle(path, bits, chroma))
        expected = oracle(banded)
        parity("ignored nonexistent reference", pix(args(banded), extra=["-r", d/"absent.yuv"]), expected)
        parity("two threads", pix(args(banded), threads=2), oracle(banded, threads=2))
        prefix = oracle(banded, n=2)
        parity("frame limit", pix(args(banded), n=2), prefix, n=2)
        parity("summary only", pix(args(banded), verbosity=0), expected, per_frame=False)

        model = ROOT / "model/vmaf_v1.0.16_3d0h.json"
        mixed = ["-r", smooth, "--model", model, "--hdr-transfer", "sdr", "--qcs"]
        alone = pix(args(banded), metrics="vmaf", extra=mixed)
        both = pix(args(banded), metrics="vmaf,cambi", extra=mixed)
        check(vmaf_lines(alone) and vmaf_lines(alone) == vmaf_lines(both), "VMAF changed")
        check("[ CAMBI" not in alone.stdout, "CAMBI was not opt-in")
        parity("mixed VMAF+CAMBI", both, expected)
        short = d / "short.yuv"
        short.write_bytes(smooth.read_bytes()[: W*H*3*2])
        p = pix(args(banded), metrics="psnr,cambi", extra=["-r", short])
        parity("shorter reference", p, prefix, n=2)
        check("reference/test lengths differ" in p.stderr, "missing common-prefix warning")

        encoded = d / "banded.mkv"
        base = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                "-pixel_format", "yuv420p10le", "-video_size", f"{W}x{H}", "-framerate", 24,
                "-i", banded, "-c:v", "ffv1", "-threads", "1", "-level", 3]
        run([*base, "-color_range", "tv", "-color_trc", "bt709", encoded])
        decoded = d / "decoded.yuv"
        run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", encoded,
             "-map", "0:v:0", "-pix_fmt", "yuv420p10le", "-f", "rawvideo", decoded])
        check(decoded.read_bytes() == banded.read_bytes(), "lossless fixture changed")
        compressed = ["-t", encoded, "--decode", "cpu"]
        baseline = pix(compressed)
        parity("compressed FFV1 without raw geometry", baseline, oracle(decoded))
        finite_window = pix(compressed, extra=["--window-frames", "2"])
        check("Summary:" in finite_window.stdout and "CAMBI-STREAM:" not in finite_window.stdout,
              "regular compressed CAMBI should keep batch summary")
        check(baseline.stdout.split("Summary:")[1].split("Total frames:")[0] ==
              finite_window.stdout.split("Summary:")[1].split("Total frames:")[0],
              "regular compressed clip summary changed")
        check(FRAME_RE.findall(baseline.stdout) == FRAME_RE.findall(finite_window.stdout),
              "regular compressed frame scores changed")
        parity("compressed FFV1 live", pix(["-t", encoded, "--decode", "cpu"],
               extra=["--cambi-window-frames", "3"]), oracle(decoded))
        for value in ("auto", "sdr", "bt1886"):
            parity("SDR EOTF choice " + value, pix(args(banded), extra=["--cambi-eotf", value]),
                   oracle(banded))
        pq_scores = {}
        for label, raw in (("smooth", smooth), ("banded", banded)):
            pq_scores[label] = parity("PQ " + label, pix(args(raw), extra=["--cambi-eotf", "pq"]),
                                      oracle(raw, eotf="pq"), eotf="pq")
        check(all(b > a for a,b in zip(pq_scores["smooth"][0],pq_scores["banded"][0])), "PQ banding order")
        check(pq_scores["banded"][0] != scores["banded"][0], "PQ must not silently use SDR")
        parity("PQ explicit HDR transfer", pix(args(banded), extra=["--hdr-transfer", "pq"]),
               oracle(banded, eotf="pq"), eotf="pq")
        parity("PQ one complete window", pix(args(banded), extra=["--cambi-eotf", "pq", "--cambi-window-frames","3"]),
               oracle(banded, eotf="pq"), eotf="pq")
        for trc, rng in (("smpte2084", "limited"), ("arib-std-b67", "limited"), ("bt709", "full")):
            unsupported = d / f"{trc}_{rng}.mp4"
            run([*base[:base.index("-c:v")], "-c:v", "libx265", "-threads", "1",
                 "-x265-params", f"lossless=1:bframes=0:pools=1:frame-threads=1:colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc:range={rng}",
                 "-color_primaries", "bt2020", "-color_trc", trc, "-colorspace", "bt2020nc",
                 "-color_range", "pc" if rng == "full" else "tv", unsupported])
            if trc == "smpte2084":
                compressed_pq = ["-t", unsupported, "--decode", "cpu"]
                baseline_pq = pix(compressed_pq)
                parity("tagged PQ auto", baseline_pq, oracle(banded, eotf="pq"), eotf="pq")
                finite_pq = pix(compressed_pq, extra=["--window-frames", "2"])
                check("Summary:" in finite_pq.stdout and "CAMBI-STREAM:" not in finite_pq.stdout,
                      "regular compressed PQ should keep batch summary")
                check(baseline_pq.stdout.split("Summary:")[1].split("Total frames:")[0] ==
                      finite_pq.stdout.split("Summary:")[1].split("Total frames:")[0],
                      "regular compressed PQ clip summary changed")
                check(PQ_FRAME_RE.findall(baseline_pq.stdout) == PQ_FRAME_RE.findall(finite_pq.stdout),
                      "regular compressed PQ frame scores changed")
                parity("tagged PQ explicit BT.1886 override",
                       pix(["-t", unsupported, "--decode", "cpu"], extra=["--cambi-eotf","bt1886"]),
                       oracle(banded))
            else:
                reject(["-t", unsupported, "--decode", "cpu"], [], "BT.1886")
                reject(["-t", unsupported, "--decode", "cpu"], ["--cambi-eotf","pq"], "BT.1886")

        reject(args(banded), ["--qcs"], "QCS-eligible")
        reject(args(banded), ["--qcs", "--qcs-range", "cambi:0:10"], "cambi")
        reject(args(banded), ["--hdr-transfer", "hlg"], "BT.1886")
        reject(args(banded), ["--hdr-transfer", "pq", "--cambi-eotf", "bt1886"], "conflicting")
        reject(args(banded, 8), ["--cambi-eotf","pq"], "10-bit")
        reject(args(banded), ["--cambi-eotf","hlg"], "expects auto")
        reject(args(banded), ["--hdr-range", "full"], "BT.1886")
        reject(args(banded), ["--model", model], "--model requires vmaf")
        reject(args(banded), [], "-r <reference>", metrics="psnr,cambi")
        reject(args(d / "missing.yuv"), [], "missing")
        empty = d / "empty.yuv"
        empty.touch()
        reject(args(empty), [], "no frames read")
        truncated = d / "truncated.yuv"
        truncated.write_bytes(banded.read_bytes()[:-1])
        reject(args(truncated), [], "truncat")
        reject(["-t", banded, "-s", "144x144", "-f", "420p:10"], [], "216x216")
        test_constant_fixture(d)
        test_nonuniform_frames(d)
    print(f"CAMBI oracle regression PASS; maximum absolute printed-score error={MAX_ERROR:.9g}")


if __name__ == "__main__":
    main()