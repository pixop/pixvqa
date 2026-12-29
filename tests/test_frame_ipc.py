"""Exercise the actual native worker without Python ML or video dependencies."""
import csv
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

from frame_reference import pq_light, psnr, pu, pu_luma, similarity, yuv444

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("PIXVQA_BIN", ROOT / "build/cpu/pixvqa")).resolve()
FIXTURE = ROOT / "tests/fixtures/fipc35.golden"
QUIT = b"FIPC/3 QUIT\n"


def begin(job=1, mode="frame", count=1, metrics="psnr", device="auto", size=32):
    full = f"0:0:{size}:{size}"
    side = "both" if set(metrics.split(",")) & {"cvqa-hdr-nr", "simplevqa", "hdr-chipqa", "cambi"} else "none"
    seq = f" qcs=on ranges=none tick-us=1 left-height={size} right-height={size}" if mode in ("buffer", "capture") else ""
    return (f"FIPC/3 BEGIN id={job} mode={mode} count={count} metrics={metrics} device={device} "
            f"threads=2 width={size} height={size} format=rgb24 left=left right=right-1 "
            "left-trc=bt709 right-trc=bt709 reference=left timebase=1:1000000 "
            f"fps-num=25 fps-den=1 fps-confidence=exact canvas={size}:{size} roi={full} "
            f"left-active={full} right-active={full} left-nr={full} right-nr={full} "
            "left-color=bt709:rgb:full:8:full:8 right-color=bt709:rgb:full:8:full:8 "
            f"left-levels=1:100:1000:1.2 right-levels=1:100:1000:1.2 nr-sides={side}{seq}\n").encode()


def header(job=1, index=0, pts=0, size=32):
    n = size * size * 3
    return (f"FIPC/3 FRAME id={job} index={index} pts={pts} duration=40000 "
            f"left-pts=unknown right-pts=-1 left-key=0:1 right-key=-1:1 left-bytes={n} right-bytes={n}\n").encode()


def end(job=1, count=1):
    return f"FIPC/3 END id={job} count={count}\n".encode()


def yuv420(rgb, w):
    # Independent floating-point implementation of the specified 709 conversion.
    luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in zip(rgb[0::3], rgb[1::3], rgb[2::3])]

    def nearest(x):
        return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)

    result = bytearray(16 + nearest(219 * y / 255) for y in luma)
    for channel, scale in [(2, 0.9278), (0, 0.7874)]:
        for row in range(0, len(luma)//w, 2):
            for col in range(0, w, 2):
                start = row * w + col
                delta = sum(rgb[3 * i + channel] - luma[i] for i in (start, start+1, start+w, start+w+1))
                result.append(128 + nearest(112 * delta / (4 * 255 * scale)))
    return result


PU = "pu21-psnr,pu21-ssim,pu21-msssim"


def begin48(w, h, metrics=PU, left="hlg", right="pq", levels=("1:100:1000:1.2", "1:100:600:1.10682356"),
            job=1, threads=2):
    def color(trc):
        return "bt709:bt709:limited:10:full:16" if trc == "bt709" else "bt2020:bt2020nc:limited:10:full:16"

    return (f"FIPC/3 BEGIN id={job} mode=frame count=1 metrics={metrics} device=cpu "
            f"threads={threads} width={w} height={h} format=rgb48le left=left right=right-2 "
            f"left-trc={left} right-trc={right} reference=left timebase=1:1000000 "
            f"fps-num=0 fps-den=1 fps-confidence=unknown canvas={w+4}:{h+2} roi=2:1:{w}:{h} "
            f"left-active=0:0:{w+4}:{h+2} right-active=1:0:{w+2}:{h+2} "
            f"left-nr=0:1:{w+3}:{h} right-nr=1:1:{w+2}:{h} "
            f"left-color={color(left)} right-color={color(right)} left-levels={levels[0]} right-levels={levels[1]} nr-sides=none\n").encode()


def payload48(a, b, job=1):
    frame = header(job=job, size=1).replace(b"-bytes=3", f"-bytes={len(a)*6}".encode())
    return frame + b"".join(struct.pack("<HHH", *rgb) for side in (a, b) for rgb in side) + end(job)


class WorkerTests(unittest.TestCase):
    def exchange(self, data, valid=True):
        reply = subprocess.run([BIN, "--frame-ipc-worker"], input=data, capture_output=True, timeout=15,
                               env={**os.environ, "PIXVQA_LEARNED_CONFIG": "none"})
        self.assertEqual(reply.returncode, 0 if valid else 2, reply.stderr + reply.stdout)
        if not valid:
            self.assertIn(b"pixvqa frame worker:", reply.stderr)
        self.assertTrue(reply.stdout.startswith(b"FIPC/3 READY "))
        self.assertNotIn(b"\r", reply.stdout)
        self.assertTrue(reply.stdout.endswith(b"\n"))
        return reply.stdout.decode("ascii").splitlines()

    def test_wire_fixture(self):
        path = FIXTURE
        requests = bytearray()
        expected = []
        for entry in path.read_text().splitlines():
            if entry.startswith("> "):
                requests.extend((entry[2:] + "\n").encode())
            elif entry.startswith("# "):
                requests.extend(bytes.fromhex(entry[2:]))
            else:
                self.assertTrue(entry.startswith("< "))
                expected.append(entry[2:])
        actual = self.exchange(requests)
        self.check_player_reports(requests, actual)
        actual[0] = re.sub(r"version=\S+ build=\S+", "version=fixture build=cpu", actual[0])
        if any("name=vmaf " in row and ",unavailable " in row for row in actual):
            expected = [row.replace(" lower=", ",unavailable lower=")
                        if row.startswith(("FIPC/3 METRIC name=vmaf ", "FIPC/3 METRIC name=cambi ")) else row
                        for row in expected]
        self.assertEqual(actual, expected)

    def check_player_reports(self, requests, replies):
        verifier = [sys.executable, ROOT / "scripts/validate_player_exports.py"]
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "replies.fipc"
            env = dict(os.environ, PIXVQA_LEARNED_CONFIG="none", PIXVQA_REAL_BIN=str(BIN),
                       PIXVQA_REPLY_LOG=str(log))
            process = subprocess.run(verifier + ["--frame-ipc-worker"], input=requests, env=env,
                                     capture_output=True, check=True, timeout=15)
            self.assertEqual(process.stdout, log.read_bytes())
            self.assertEqual(replies, process.stdout.decode("ascii").splitlines())
            hello = dict(item.split("=", 1) for item in replies[0].split()[2:])
            job = dict(job_id=1, mode="buffer", status="complete", coverage="complete",
                       processed_pairs=2, span_us=80000)
            worker = dict(protocol="FIPC/3.5", version=hello["version"], build=hello["build"])
            timeline = [dict(index=i, pts_us=t, left_pts_us=t, right_pts_us=t,
                             left_key=f"{t}:0", right_key=f"{t}:0") for i, t in enumerate((0, 40000))]
            summaries, samples, sampling = [], [], {}
            for metric in ("psnr", "xpsnr"):
                plan = next(dict(item.split("=", 1) for item in line.split()[2:]) for line in replies
                            if " PLAN " in line and f"metric={metric} " in line)
                sampling[metric] = dict(strategy="frame", step=1, offset=0, window=None, minimum=1, intervals=2, tail_frames=0)
                score = dict(metric=metric, side="pair", status="positive-infinity", input=plan["input"],
                             kind="per-frame", experimental=False, effective_transfer="bt709",
                             value=None, raw=None, reason=None)
                samples.extend(dict(**score, **t) for t in timeline)
                summaries.append(dict(**score, minimum_status="positive-infinity", minimum=None,
                                      samples=2, excluded=0, worst_index=0, worst_pts_us=0,
                                      qcs=100, qcs_lower=30, qcs_upper=50, qcs_status="ok"))
            report = dict(schema_version=2, job=job, worker=worker, timeline=timeline,
                          summaries=summaries, samples=samples, sampling=sampling)
            json_path = Path(folder) / "job.json"
            json_path.write_text(json.dumps(report))
            csv_path = Path(folder) / "job.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                columns = ["schema_version", "record", "field", "data"] + list(timeline[0]) + list(summaries[0])
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                for kind in ("job", "worker"):
                    for key, value in report[kind].items():
                        writer.writerow(dict(schema_version=2, record=kind, field=key, data=value))
                for metric, schedule in sampling.items():
                    for field, value in schedule.items():
                        writer.writerow(dict(schema_version=2, record="sampling", metric=metric, field=field, data=value))
                for kind, rows in (("pair", timeline), ("sample", samples), ("summary", summaries)):
                    for row in rows:
                        writer.writerow(dict(schema_version=2, record=kind, **row))
            run = subprocess.run(verifier + [log, json_path, csv_path], capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stderr)
            # A syntactically valid report can still disagree with the original worker.
            summaries[0]["qcs"] = 99
            json_path.write_text(json.dumps(report))
            run = subprocess.run(verifier + [log, json_path], capture_output=True, timeout=5)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"qcs", run.stderr)
            # Even if the worker and file agree, check the trace independently.
            log.write_bytes(process.stdout.replace(b"qcs=100", b"qcs=99", 1))
            run = subprocess.run(verifier + [log, json_path], capture_output=True, timeout=5)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"QCS from exported samples", run.stderr)
            # Missing QCS alone still leaves a complete measurement.
            summaries[0].update(qcs=None, qcs_status="unavailable", qcs_reason="unknown-cadence")
            json_path.write_text(json.dumps(report))
            log.write_bytes(process.stdout.replace(b"qcs=100 qcs-reason=none", b"qcs=none qcs-reason=unknown-cadence", 1))
            run = subprocess.run(verifier + [log, json_path], capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_stream_cancel_and_reuse(self):
        pair = bytes(32*32*6)
        for mode, count in (("stream", 2), ("buffer", 2), ("capture", 0)):
            data = (begin(1, mode, count) + header(1, 0, -40000) + pair + header(1, 1, 0) + pair + end(1, 2) +
                    begin(2, mode, count if mode == "buffer" else 0) + header(2, 0) + pair + b"FIPC/3 CANCEL id=2\n" +
                    begin(3) + header(3, pts="unknown") + pair + end(3) + QUIT)
            lines = self.exchange(data)[1:]
            summary = "" if mode == "stream" else "SUMMARY "
            self.assertEqual([x.split()[1] for x in lines],
                             ("PLAN ACCEPT SCORE ACK SCORE ACK " + summary +
                              "DONE PLAN ACCEPT SCORE ACK DONE PLAN ACCEPT SCORE ACK DONE").split())
            self.assertEqual(lines[4], "FIPC/3 SCORE id=1 index=1 metric=psnr side=pair value=inf")
            self.assertIn("FIPC/3 DONE id=1 count=2 span-us=80000 status=ok", lines)
            self.assertIn("FIPC/3 DONE id=2 count=1 span-us=40000 status=cancelled", lines)
            self.assertEqual(lines[-1], "FIPC/3 DONE id=3 count=1 span-us=unknown status=ok")

    def test_unsupported_jobs_do_not_read_pixels(self):
        for request, reason in [
            (begin(metrics="unknown-metric"), "unsupported-metric"),
            (begin(size=31), "requires-even-dimensions"),
            (begin(metrics="ssim,msssim", size=20), "requires-22x22"),
            (begin().replace(b"left-trc=bt709", b"left-trc=hlg"), "requires-rgb48le-for-hdr"),
            (begin().replace(b"right-trc=bt709", b"right-trc=pq"), "requires-rgb48le-for-hdr"),
            (begin().replace(b"rgb24", b"rgb48"), "unsupported-wire-format"),
            (begin(metrics="psnr,simplevqa", device="mps"), "unsupported-device"),
            *((begin(device=d), "unsupported-device") for d in ("gpu", "cuda", "mps")),
        ]:
            with self.subTest(request=request):
                lines = self.exchange(request + begin(2) + b"FIPC/3 CANCEL id=2\n" + QUIT)[1:]
                self.assertIn("reason=" + reason, lines[0])
                self.assertEqual(lines[-4], "FIPC/3 DONE id=1 count=0 span-us=0 status=unavailable")
                self.assertEqual(lines[-1], "FIPC/3 DONE id=2 count=0 span-us=0 status=cancelled")

    def test_native_cli_parity(self):
        size = 128
        a = bytes((i*37 + i//17) % 256 for i in range(size * size * 3))
        b = bytes(min(255, v + (i % 7) * 3) for i, v in enumerate(a))
        metrics = "psnr,ssim,msssim"
        data = (begin(1, "buffer", 3, metrics, "cpu", size) +
                b"".join(header(1, i, 40000*i, size) + pair for i, pair in enumerate([a+b, a+a, a+b])) +
                end(1, 3) + QUIT)
        scores = [{}, {}, {}]
        for line in self.exchange(data):
            if line.startswith("FIPC/3 SCORE "):
                fields = dict(p.split("=") for p in line.split()[2:])
                scores[int(fields["index"])][fields["metric"]] = float(fields["value"])
        self.assertEqual(scores[0], scores[2])
        self.assertEqual(scores[1]["psnr"], math.inf)
        for metric in ("ssim", "msssim"):
            self.assertAlmostEqual(scores[1][metric], 1, places=8)
        # Also check the portable worker, which has no file CLI of its own.
        for key, expected in (("psnr", 31.15991135153561), ("ssim", 0.99606347193166), ("msssim", 0.99870544136731)):
            self.assertAlmostEqual(scores[0][key], expected, places=9)
        if os.environ.get("PIXVQA_FRAME_WORKER_ONLY") == "ON":
            return
        with tempfile.TemporaryDirectory() as tmp:
            ref, test = Path(tmp)/"ref.yuv", Path(tmp)/"test.yuv"
            ref.write_bytes(yuv420(a, size))
            test.write_bytes(yuv420(b, size))
            cli = subprocess.run([BIN, "--metrics", metrics, "-r", ref, "-t", test, "-s", f"{size}x{size}",
                                  "-f", "420p:8", "-v", "1"], cwd=tmp, capture_output=True, text=True, timeout=15)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            for name, label, delta in (("psnr", "PSNR", 0.005), ("ssim", "SSIM", 5e-7), ("msssim", "MS-SSIM", 5e-7)):
                match = re.search(r"\[ " + label + r" .*?avg:([0-9.]+)", cli.stdout)
                self.assertIsNotNone(match, cli.stdout)
                self.assertAlmostEqual(scores[0][name], float(match.group(1)), delta=delta)

    def scores48(self, w, h, a, b, **kwargs):
        self.assertEqual(len(a), w * h)
        self.assertEqual(len(b), w * h)
        lines = self.exchange(begin48(w, h, **kwargs) + payload48(a, b) + QUIT)
        self.assertTrue(lines[-1].endswith("status=ok"), lines)
        return {r["metric"]: (float(r["value"]), r.get("clamp"))
                for r in (dict(k.split("=") for k in line.split()[2:]) for line in lines if " SCORE " in line)}

    def test_pu21_display_light_oracle(self):
        # Full-resolution, odd, colored, with two MS-SSIM scales and asymmetric peaks.
        w, h = 23, 21
        rows = [line.split() for line in FIXTURE.with_name("hlg_pq.tsv").read_text().splitlines()[1:]]
        for peak in (100, 600, 1000, 4000):
            samples = [r for r in rows if int(r[0]) == peak]
            pixels = [samples[(i * 13 + i // w) % len(samples)] for i in range(w*h)]
            a = [tuple(map(int, x[2:5])) for x in pixels]
            an = [tuple(map(float, x[5:8])) for x in pixels]
            b = [tuple(min(65535, int(v) + (i*227) % 3100) for v in x[8:11]) for i, x in enumerate(pixels)]
            bn = [tuple(map(pq_light, rgb)) for rgb in b]
            levels = (f"2:203:{peak}:{samples[0][1]}", "0.5:100:1000:1.2")
            actual = self.scores48(w, h, a, b, levels=levels)
            expected = psnr([tuple(map(pu, x)) for x in an], [tuple(map(pu, x)) for x in bn], 256)
            ssim, ms = similarity(list(map(pu_luma, an)), list(map(pu_luma, bn)), w, h, 256)
            for name, value in zip(PU.split(","), (expected, ssim, ms)):
                self.assertAlmostEqual(actual[name][0], value, delta=5e-6 if name.endswith("psnr") else 2e-8)
                self.assertEqual(actual[name][1], "both")
            reverse = self.scores48(w, h, b, a, left="pq", right="hlg", levels=levels[::-1], threads=1)
            for metric, score in actual.items():
                self.assertAlmostEqual(score[0], reverse[metric][0], delta=1e-12)
                self.assertEqual(score[1], reverse[metric][1])
                self.assertEqual(score, self.scores48(w, h, a, b, metrics=metric, levels=levels)[metric])

    def test_hlg_levels_clamp_and_native_pq(self):
        neutral = [(49151,)*3]
        levels = ("1:100:600:1.1068235635757446", "1:203:1000:1.2000000476837158")
        actual = self.scores48(1, 1, neutral, neutral, metrics="psnr,pu21-psnr", right="hlg", levels=levels)
        self.assertEqual(actual["psnr"][0], math.inf)
        self.assertAlmostEqual(actual["pu21-psnr"][0],
                               20*math.log10(256 / (pu(203.14739849) - pu(137.94594560))), delta=2e-6)
        self.assertEqual(actual["pu21-psnr"][1], "none")
        for a, b, clamp in [(0, 65535, "left"), (65535, 0, "right")]:
            result = self.scores48(1, 1, [(a,)*3], [(b,)*3], metrics="pu21-psnr", left="pq")
            self.assertEqual(result["pu21-psnr"][1], clamp)
            self.assertAlmostEqual(result["pu21-psnr"][0], 20*math.log10(256/(pu(10000) - pu(0))), places=9)
        # One RGB48 code in a single channel must survive. No YUV or PQ round trip.
        a, b = [(45000, 30000, 7843)], [(45000, 30001, 7843)]
        pq = self.scores48(1, 1, a, b, metrics="pu21-psnr", left="pq")
        self.assertAlmostEqual(pq["pu21-psnr"][0],
                               20*math.log10(256*math.sqrt(3)/abs(pu(pq_light(30000))-pu(pq_light(30001)))), delta=1e-6)

    def test_rgb48_sample_conversion(self):
        w, h = 23, 21
        a = [(0, 0, 0), (65535,)*3, (65535, 0, 0), (0, 0, 65535)]
        a += [((i*8153) % 65536, (i*13) % 65536, (i*4507) % 65536) for i in range(w*h-4)]
        b = [tuple((v+i*7) % 65536 for v in rgb) for i, rgb in enumerate(a)]
        for transfer in ("bt709", "hlg", "pq"):
            scores = self.scores48(w, h, a, b, left=transfer, right=transfer, metrics="psnr,ssim,msssim")
            u, v = [[yuv444(rgb, transfer != "bt709") for rgb in picture] for picture in (a, b)]
            self.assertAlmostEqual(scores["psnr"][0], psnr(u, v, 65535), places=9)
            all_planes = [similarity(x, y, w, h, 65535) for x, y in zip(zip(*u), zip(*v))]
            for i, name in enumerate(("ssim", "msssim")):
                self.assertAlmostEqual(scores[name][0], sum(p[i] for p in all_planes)/3, places=9)
            if transfer == "bt709":
                changed = self.scores48(w, h, a, b, left=transfer, right=transfer, metrics="psnr,ssim,msssim",
                                        levels=("2:203:1000:1.2", "0.5:100:600:1"))
                self.assertEqual(scores, changed)

    @unittest.skipIf(os.environ.get("PIXVQA_FRAME_WORKER_ONLY") == "ON", "portable worker has no file CLI")
    def test_exact_display_light_file_parity(self):
        # 0, 1/3, 2/3 and 1 are representable in both 10-bit limited YUV
        # and RGB48. Use these exact neutrals to isolate the shared scorer.
        w, h = 57, 43
        groups = [[(i//6 + i//w + int(k and i%3 == 0)) % 4 for i in range(w*h)] for k in range(2)]
        a, b = [[(21845 * v,)*3 for v in group] for group in groups]
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp)/"ref.yuv", Path(tmp)/"test.yuv"]
            for path, group in zip(files, groups):
                yuv = [64 + (876//3)*v for v in group] + [512] * (2*w*h)
                path.write_bytes(struct.pack(f"<{len(yuv)}H", *yuv))
            for transfer in ("pq", "hlg"):
                levels = "1:100:100:0.8459066152572632"
                ipc = self.scores48(w, h, a, b, left=transfer, right=transfer, levels=(levels, levels))
                args = [BIN, "-r", files[0], "-t", files[1], "-s", f"{w}x{h}", "-f", "444p:10",
                        "--device", "cpu", "--qcs", "--metrics", PU, "--hdr-transfer", transfer,
                        "--hdr-primaries", "bt2020", "--hdr-matrix", "bt2020nc", "--hdr-range", "limited", "-v", "0"]
                if transfer == "hlg":
                    args.extend(["--hdr-peak-nits", "100", "--hdr-hlg-gamma", "0.8459066152572632"])
                cli = subprocess.run(args, cwd=tmp, capture_output=True, text=True, timeout=15,
                                     env=dict(os.environ, PIXVQA_QCS_TRACE="1"))
                self.assertEqual(cli.returncode, 0, cli.stderr)
                scores = dict(re.findall(r"qcs_sample (pu21-[a-z]+) ([0-9.eE+-]+)", cli.stderr))
                self.assertEqual(set(ipc), set(scores))
                for name, value in scores.items():
                    self.assertAlmostEqual(ipc[name][0], float(value), delta=1e-10)

    def test_rgb48_stream_recomputes_cached_scores(self):
        n = 11 * 11
        begin_job = begin48(11, 11, metrics="pu21-msssim,pu21-ssim,pu21-psnr", left="pq")
        data = bytearray(begin_job.replace(b"mode=frame count=1", b"mode=stream count=3"))
        for index, value in enumerate((30000, 0, 30000)):
            block = payload48([(30000,)*3]*n, [(value,)*3]*n)
            data.extend(block[:-len(end())].replace(b"index=0", f"index={index}".encode(), 1))
        lines = self.exchange(data + end(count=3) + QUIT)
        scores = [line.partition("metric=")[2] for line in lines if " SCORE " in line]
        self.assertEqual(len(scores), 9)
        self.assertEqual(scores[:3], scores[6:])
        self.assertIn("value=inf clamp=none", scores[2])
        for before, after in zip(scores[:3], scores[3:6]):
            self.assertNotEqual(before.split()[2], after.split()[2])
            self.assertIn("clamp=right", after)

    def test_rgb48_retains_every_pixel_above_hd(self):
        # A single changed RGB component in the last pixel of an odd 1921x1081
        # crop catches hidden sampling caps, even alignment or stride rounding.
        w, h = 1921, 1081
        n = w*h
        a = struct.pack("<3H", 30000, 30000, 30000) * n
        b = a[:-2] + struct.pack("<H", 40000)
        frame = header(size=1).replace(b"-bytes=3", f"-bytes={len(a)}".encode())
        lines = self.exchange(begin48(w, h, "pu21-psnr", left="pq") + frame + a + b + end() + QUIT)
        score = float(next(line for line in lines if " SCORE " in line).split("value=")[1].split()[0])
        delta = pu(pq_light(40000)) - pu(pq_light(30000))
        self.assertAlmostEqual(score, 10 * math.log10(256**2 * (3*n) / delta**2), places=8)

    def test_rgb48_preflight_and_framing(self):
        for request, reason in [
            (begin48(5, 7, "pu21-ssim"), "requires-11x11"),
            (begin48(5, 7, "psnr"), "different-sample-domains"),
            (begin48(5, 7, left="bt709"), "mixed-sdr-hdr-use-builtin"),
            (begin48(5, 7, left="bt709", right="bt709"), "requires-hdr-pair"),
            (begin48(5, 7, left="unknown"), "unsupported-transfer"),
            (begin48(5, 7).replace(b":bt2020nc:", b":bt2020c:"), "requires-bt2020-hdr"),
            (begin48(5, 7).replace(b":full:16", b":limited:16"), "requires-full-range-rgb-at-wire-depth"),
            (begin48(5, 7).replace(b":full:16", b":full:10"), "requires-full-range-rgb-at-wire-depth"),
            (begin48(5, 7).replace(b"rgb48le", b"rgb48be"), "unsupported-wire-format"),
            (begin48(5, 7).replace(b":limited:10", b":unknown:10"), "unknown-source-range-or-depth"),
        ]:
            with self.subTest(request=request):
                lines = self.exchange(request + begin(2) + b"FIPC/3 CANCEL id=2\n" + QUIT)
                self.assertIn("reason=" + reason, lines[1])
                self.assertTrue(lines[-4].endswith("status=unavailable"))
        valid = begin48(5, 7)
        for old, bad in [
            (b"roi=2", b"roi=1:2"), (b"roi=2", b"roi=0"), (b"roi=2", b"roi=2147483647"),
            (b"roi=2:1:5:7", b"roi=2:1:4:7"), (b"canvas=9", b"canvas=8"),
            (b"left-nr=0:1:8:7", b"left-nr=0:1:9:9"), (b"right-color", b"x-color"),
            (b"1000:1.2", b"1000:0"), (b"1000:1.2", b"1000:nan"), (b"1000:1.2", b"1000:inf"),
            (b"1000:1.2", b"1000:1e400"), (b"1000:1.2", b"1000:1.2x"), (b"1000:1.2", b"10001:1.2"),
            (b"1:100:1000", b"0:100:1000"), (b"1:100:1000", b"1:0:1000"),
        ]:
            with self.subTest(bad=bad):
                self.exchange(valid.replace(old, bad) + b"FIPC/3 CANCEL id=1\n", valid=False)
        self.exchange(begin48(4096, 2161), valid=False)
        self.exchange(valid + header(size=5), valid=False)
        self.exchange(valid + header(size=1).replace(b"-bytes=3", b"-bytes=210") + bytes(419), valid=False)

    def test_reject_unnegotiated_fields_before_accept(self):
        for request, extra in [
            (begin(), b"future=on"),
            (begin(), b"opt-cvqa-interval=1"),
            (begin(metrics="cvqa-hdr-nr"), b"opt-cvqa-interval=nan"),
            (begin(metrics="vmaf"), b"opt-vmaf-distance=2h"),
            (begin(), b"deferred=on"),
            (begin(), b"opt-unadvertised=1"),
            (begin(), b"nr-sides=left"),
            (begin48(32, 32, "psnr", left="pq"), b"nr-sides=both"),
            (begin48(32, 32, "cvqa-hdr-nr"), b"nr-sides=none"),
            (begin48(32, 32, "psnr"), b"deferred=on vmaf-distance=3h"),
        ]:
            with self.subTest(extra=extra):
                replies = self.exchange(request.rstrip() + b" " + extra + b"\n", valid=False)
                self.assertEqual(len(replies), 1, replies)  # READY only

    def test_reject_bad_control_and_payload(self):
        pair = bytes(32 * 32 * 6)
        for data in [
            b"FIPC/2 QUIT\n", b"FIPC/3 QUIT", b"FIPC/3 QUIT\r\n", b"A" * 4097, b"FIPC/3 \0\n", b"FIPC/3 END id=1 count=0\n",
            begin(job=0), begin(job=-1), begin(job=2**64), begin(count=0), begin(mode="unknown"), begin(mode="stream", count=1000001),
            begin(size=0), begin(size=8193), begin(size=8192), begin(metrics="psnr,psnr"), begin(metrics="ssim,"),
            begin(metrics=",".join(f"m{i}" for i in range(33))), begin().replace(b"id=1", b"id=1 id=2"),
            begin().replace(b"threads=2", b"threads=257"), begin().replace(b"fps-den=1", b"fps-den=0"),
            begin().replace(b"fps-num=25", b"fps-num=0"), begin().replace(b"reference=left", b"reference=right"),
            begin() + header(job=2), begin() + header(index=1), begin() + header(pts=2**63),
            begin() + header().replace(b"left-bytes=3072", b"left-bytes=1"), begin() + header() + pair[:-1],
            begin() + header() + pair + end(count=2), begin() + header() + pair + header(index=1),
            begin(mode="stream", count=2) + header() + pair + header(index=1, pts=-1),
            begin() + b"FIPC/3 CANCEL id=2\n", begin() + end(), begin(),
            begin() + b"FIPC/3 CANCEL id=1\n" + begin() + b"FIPC/3 CANCEL id=1\n",
            begin(2) + b"FIPC/3 CANCEL id=2\n" + begin() + b"FIPC/3 CANCEL id=1\n",
        ]:
            with self.subTest(request=data[:270]):
                self.exchange(data, valid=False)


if __name__ == "__main__":
    unittest.main()
