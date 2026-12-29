"""Sequence scoring tests with the real C++ worker and no ML dependencies."""
import math
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from frame_cvqa import BIN, METRIC, Worker, mock_config
from frame_sequence import begin_sequence, qcs, sequence


def image(i, side):
    return struct.pack("<HHH", *([((17 if side == "left" else 61)*i % 256)*257]*3)) * 144


def summaries(records):
    return {(r["metric"], r["side"]): r for r in records if r["op"] == "SUMMARY"}


class Sequences(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = mock_config(self.root)

    def test_midpoints_and_qcs(self):
        with Worker(self.config, TEST_BACKEND="sequence") as w:
            for fps in ((24, 1), (25, 1), (30, 1), (50, 1), (60, 1), (30000, 1001), (24000, 1001), (49, 2)):
                step = round(fps[0]/fps[1])
                for mode in ("buffer", "capture"):
                    frames = step*3 + step-1
                    r = sequence(w, 12, 12, frames, image, mode=mode, fps=fps, origin=-3000000,
                                 transfers=("pq", "pq"), ranges=METRIC+":2:7")
                    self.assertEqual(r[-1]["status"], "ok")
                    for side, mult in (("left", 17), ("right", 61)):
                        trace = [s for s in r if s["op"] == "SCORE" and s["side"] == side]
                        ids = [step//2 + i*step for i in range(3)]
                        self.assertEqual([int(s["index"]) for s in trace], ids)
                        raw = [(i*mult % 256)/255 for i in ids]
                        values = [10*x*x for x in raw]
                        self.assertEqual([float(s["value"]) for s in trace], values)
                        summary = summaries(r)[METRIC, side]
                        self.assertEqual(summary["samples"], "3")
                        self.assertEqual(int(summary["worst-index"]), ids[values.index(min(values))])
                        self.assertAlmostEqual(float(summary["qcs"]), qcs(values, 2, 7), places=11)
                        self.assertAlmostEqual(float(summary["value"]), 10*(sum(raw)/3)**2, places=5)
        # A capture with an unknown count can receive a midpoint in the tail.
        # It must never ask the model to infer from an incomplete interval.
        self.assertEqual(len(list(self.root.glob("*.rgb"))), 8*2*3*2)

    def test_one_pool_per_complete_side(self):
        with Worker(self.config, TEST_BACKEND="sequence") as w:
            opts = dict(mode="capture", mos_heights=(1080, 2160), transfers=("hlg", "bt709"))
            sequence(w, 12, 12, 70, image, cancel=65, **opts)
            sequence(w, 12, 12, 40, image, **opts)
            self.assertFalse((self.root / "pools").exists())
            result = sequence(w, 12, 12, 60, image, **opts)
            self.assertEqual(len(summaries(result)), 2)
            result = sequence(w, 12, 12, 90, image, sides="right", **opts)
            self.assertEqual(set(summaries(result)), {(METRIC, "right")})
        self.assertEqual((self.root / "pools").read_text().splitlines(),
                         ["POOL 2 pq 1080", "POOL 2 sdr 2160", "POOL 3 sdr 2160"])

    def test_mos_negotiation_and_routes(self):
        with Worker(self.config, TEST_BACKEND="sequence") as w:
            self.assertIn("mos", w.metrics[METRIC]["flags"].split(","))
            for mode in ("buffer", "capture"):
                for transfers, heights, methods, expected in (
                        (("hlg", "pq"), (1080, 2160), ("anchor", "anchor"), ("3.25", "3.25")),
                        (("bt709", "pq"), (720, 1080), ("extrapolated", "anchor"), ("2.75", "3.25")),
                        (("bt709", "hlg"), (720, 1440), ("extrapolated", "interpolated"), ("2.75", "3.25")),
                        (("pq", "srgb"), (4320, 540), ("extrapolated", "extrapolated"), ("3.25", "2.75"))):
                    opts = dict(mode=mode, transfers=transfers, interval=.25)
                    uncropped = summaries(sequence(w, 12, 12, 32, image, **opts))
                    r = sequence(w, 12, 12, 32, image, mos_heights=heights, **opts)
                    self.assertEqual(r[-1]["status"], "ok")
                    self.assertFalse(any("estimated-mos" in s for s in r if s["op"] != "SUMMARY"))
                    model = next(row for row in r if row["op"] == "MODEL")
                    for i, side in enumerate(("left", "right")):
                        note = None if methods[i] == "anchor" else f"{heights[i]}p,_provisional"
                        self.assertEqual(model.get("text-mos-note-" + side), note)
                        summary = summaries(r)[METRIC, side]
                        self.assertEqual(summary.pop("mos-height"), str(heights[i]))
                        self.assertEqual(summary.pop("mos-method"), methods[i])
                        self.assertEqual(summary.pop("mos-version"), "fixture")
                        self.assertEqual(summary.pop("mos-reason"), "none")
                        self.assertEqual(summary.pop("estimated-mos"), expected[i])
                        summary.pop("id")
                        before = uncropped[METRIC, side]
                        for field in ("id", "estimated-mos", "mos-height", "mos-method", "mos-version", "mos-reason"):
                            before.pop(field)
                        self.assertEqual(summary, before)

    def test_optional_mos_failures(self):
        for backend, reason in (("bad-pool", "pool-mismatch"), ("missing-mos", "calibration-unavailable"),
                                ("bad-mos", "calibration-unavailable")):
            with Worker(self.config, TEST_BACKEND=backend) as w:
                r = sequence(w, 12, 12, 64, image, mos_heights=(1080, 2160), sides="right")
                s = summaries(r)[METRIC, "right"]
                self.assertEqual(s["mos-reason"], reason)
                for key in ("estimated-mos", "mos-method", "mos-version"):
                    self.assertEqual(s[key], "none")
                self.assertEqual(s["value"] == "none", backend == "bad-pool")
                self.assertEqual(r[-1]["status"], "partial" if backend == "bad-pool" else "ok")

    def test_hlg_buffer_capture_equivalence(self):
        def neutral(i, side):
            # HLG neutral 75% at 1,000 nits and its independent PQ16 rendering.
            v = (49151 if side == "left" else 38060) if i % 3 else 0
            return struct.pack("<HHH", v, v, v)*144

        with Worker(self.config, TEST_BACKEND="sequence") as w:
            traces = []
            for mode in ("buffer", "capture"):
                r = sequence(w, 12, 12, 50, neutral, mode=mode, interval=.25, metrics="pu21-psnr,"+METRIC)
                self.assertEqual(r[-1]["status"], "ok")
                summary = summaries(r)
                self.assertEqual(summary["pu21-psnr", "pair"]["samples"], "50")
                sides = []
                for side in ("left", "right"):
                    trace = [item for item in r if item["op"] == "SCORE" and item.get("side") == side]
                    self.assertEqual([int(s["index"]) for s in trace], [4, 12, 20, 28, 36, 44])
                    plan, = [s for s in r if s["op"] == "PLAN" and s["metric"] == METRIC and s["side"] == side]
                    self.assertEqual(plan["effective"], "pq")
                    values = [float(s["value"]) for s in trace]
                    sides.append(values)
                    expected = [10*(148/255)**2 if k % 3 else 0 for k in (4, 12, 20, 28, 36, 44)]
                    self.assertAlmostEqual(float(summary[METRIC, side]["qcs"]), qcs(expected, 0, 10), places=10)
                self.assertEqual(*sides)
                traces.append(sides)
            self.assertEqual(*traces)

    def test_short_off_missing_and_cancel(self):
        with Worker(self.config) as w:
            r = sequence(w, 12, 12, 50, image, metrics="pu21-ssim,"+METRIC)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertEqual([s["reason"] for s in r if s["op"] == "SKIP"], ["need-two-complete-intervals"]*2)
            self.assertNotEqual(summaries(r)["pu21-ssim", "pair"]["qcs"], "none")
            self.assertFalse((self.root / "loads").exists())
            r = sequence(w, 12, 12, 50, image, mode="capture")
            self.assertEqual(summaries(r)[METRIC, "left"]["reason"], "need-two-complete-intervals")
            r = sequence(w, 12, 12, 90, image, mode="capture", cancel=48)
            self.assertEqual(r[-1]["status"], "cancelled")
            self.assertFalse(summaries(r))
            r = sequence(w, 12, 12, 60, image, qcs="off", sides="right")
            self.assertEqual(set(summaries(r)), {(METRIC, "right")})
            self.assertEqual(summaries(r)[METRIC, "right"]["qcs-reason"], "disabled")
            self.assertEqual(summaries(r)[METRIC, "right"]["samples"], "2")
            self.assertEqual(len((self.root / "loads").read_text().splitlines()), 1)
        with Worker("none") as w:
            r = sequence(w, 12, 12, 60, image, metrics="pu21-psnr,"+METRIC)
            skipped = [s for s in r if s["op"] == "SKIP"]
            self.assertEqual([s["reason"] for s in skipped], ["cvqa-not-configured"]*2)
            self.assertEqual([s["hint"] for s in skipped], ["is_not_configured_in_PixVQA"]*2)
            self.assertEqual(summaries(r)["pu21-psnr", "pair"]["samples"], "60")

    def test_cadence_checks_and_side_failure(self):
        metrics = "pu21-psnr,"+METRIC
        with Worker(self.config) as w:
            for fps, delta, reason in (((0, 1), 0, "unknown-cadence"), ((25, 1), 5000, "irregular-cadence")):
                pts = [k*40000 + (delta if k == 17 else 0) for k in range(60)]
                r = sequence(w, 12, 12, 60, image, metrics="pu21-psnr", fps=fps, timestamps=pts)
                self.assertEqual(r[-1]["status"], "ok")
                self.assertEqual(summaries(r)["pu21-psnr", "pair"]["qcs-reason"], reason)
                r = sequence(w, 12, 12, 60, image, metrics=metrics, fps=fps, timestamps=pts)
                self.assertEqual(r[-1]["status"], "partial")
                self.assertEqual(summaries(r)["pu21-psnr", "pair"]["qcs-reason"], reason)
                self.assertEqual(summaries(r)["pu21-psnr", "pair"]["samples"], "60")
                self.assertTrue(all(m["qcs"] == "none" for m in summaries(r).values()))
            pts = [1000*round(k*1001/30) for k in range(90)]
            r = sequence(w, 12, 12, 90, image, fps=(30000, 1001), timestamps=pts, tick=1000)
            self.assertEqual(r[-1]["status"], "ok")
        with Worker(self.config, TEST_BACKEND="oom") as w:
            r = sequence(w, 12, 12, 90, image, metrics=metrics)
            s = summaries(r)
            self.assertEqual(s[METRIC, "left"]["excluded"], "1")
            self.assertEqual(s[METRIC, "left"]["qcs-reason"], "incomplete-samples")
            self.assertEqual(s[METRIC, "right"]["qcs"], "75")
            self.assertEqual(s["pu21-psnr", "pair"]["samples"], "90")

    @unittest.skipIf(os.environ.get("PIXVQA_FRAME_WORKER_ONLY") == "ON", "portable worker has no file CLI")
    def test_hlg_cli_qcs(self):
        # The four neutral levels are exactly representable in both
        # limited 10-bit YUV and full-range RGB48. Include an outlier,
        # perfect frames and boundaries inside the score distribution.
        w, h = 57, 43
        n = w * h
        groups = [((i//6 + i//w) % 4) for i in range(n)]
        amounts = (0, 29, 13, 1, 0, 11)
        planes = {"left": [groups]*len(amounts),
                  "right": [[(v + int(k and i % k == 0)) % 4 for i, v in enumerate(groups)] for k in amounts]}

        def source(index, side):
            return b"".join(struct.pack("<HHH", *([v*21845]*3)) for v in planes[side][index])

        metrics = {"pu21-psnr": "PU21-PSNR", "pu21-ssim": "PU21-SSIM", "pu21-msssim": "PU21-MS-SSIM"}
        ranges = {"pu21-psnr": (-5, 50), "pu21-ssim": (0.25, 1), "pu21-msssim": (0.5, 1)}
        levels = "1:100:100:0.8459066152572632"
        paths = []
        for side in planes:
            path = self.root / (side+".yuv")
            with path.open("wb") as f:
                for plane in planes[side]:
                    yuv = [64 + 292*v for v in plane] + [512]*(2*n)
                    f.write(struct.pack(f"<{3*n}H", *yuv))
            paths.append(path)
        bounds = ",".join(f"{key}={lo}:{hi}" for key, (lo, hi) in ranges.items())
        cli = subprocess.run([BIN, "-r", paths[0], "-t", paths[1], "-s", f"{w}x{h}", "-f", "444p:10",
                              "--device", "cpu", "--qcs", "--qcs-range", bounds, "--metrics", ",".join(metrics),
                              "--hdr-transfer", "hlg", "--hdr-primaries", "bt2020", "--hdr-matrix", "bt2020nc",
                              "--hdr-range", "limited", "--hdr-peak-nits", "100", "--hdr-hlg-gamma",
                              "0.8459066152572632", "-v", "0"], cwd=self.root, capture_output=True, text=True,
                             env=dict(os.environ, PIXVQA_QCS_TRACE="1"), timeout=15)
        self.assertEqual(cli.returncode, 0, cli.stderr)
        with Worker("none") as worker:
            for mode in ("buffer", "capture"):
                results = sequence(worker, w, h, len(amounts), source, mode=mode, metrics=",".join(metrics),
                                   ranges=bounds.replace("=", ":"), levels=(levels, levels), transfers=("hlg", "hlg"))
                for metric, label in metrics.items():
                    trace = [float(v) for v in re.findall(r"qcs_sample " + metric + r" (\S+)", cli.stderr)]
                    actual = [float(r["value"]) for r in results if r["op"] == "SCORE" and r["metric"] == metric]
                    self.assertEqual(len(trace), len(amounts))
                    self.assertEqual(len(actual), len(trace))
                    for expected, value in zip(trace, actual):
                        self.assertAlmostEqual(expected, value, delta=1e-10)
                    summary = summaries(results)[metric, "pair"]
                    qcs_cli = re.search(label + r"-QCS value:([0-9.]+)", cli.stdout)
                    self.assertIsNotNone(qcs_cli, cli.stdout)
                    self.assertAlmostEqual(float(summary["qcs"]), float(qcs_cli.group(1)), delta=1e-6)
                    self.assertAlmostEqual(float(summary["qcs"]), qcs(trace, *ranges[metric]), delta=1e-10)

    def test_native_pooling_and_boundaries(self):
        with Worker("none") as w:
            for metric in ("psnr", "pu21-psnr", "ssim", "msssim", "pu21-ssim", "pu21-msssim"):
                r = sequence(w, 12, 12, 5, image, transfers=("pq", "pq"), metrics=metric)
                scores = [float(s["value"]) for s in r if s["op"] == "SCORE"]
                summary = summaries(r)[metric, "pair"]
                if "psnr" in metric:
                    self.assertTrue(math.isinf(scores[0]))
                    average = -10*math.log10(sum(10**(-v/10) for v in scores)/5)
                else:
                    average = sum(scores)/5
                self.assertAlmostEqual(float(summary["value"]), average, places=10)
                bounds = float(summary["lower"]), float(summary["upper"])
                self.assertAlmostEqual(float(summary["qcs"]), qcs(scores, *bounds), places=10)
                r = sequence(w, 12, 12, 1, image, transfers=("pq", "pq"), metrics=metric)
                self.assertEqual(summaries(r)[metric, "pair"]["qcs-reason"], "need-two-samples")

    def test_disagreeing_model_pool(self):
        with Worker(self.config, TEST_BACKEND="bad-pool") as w:
            records = sequence(w, 12, 12, 60, image, mode="capture", metrics="pu21-ssim,"+METRIC)
            self.assertEqual(records[-1]["status"], "partial")
            summary = summaries(records)
            for side in ("left", "right"):
                self.assertEqual(summary[METRIC, side]["reason"], "pool-mismatch")
                self.assertEqual(summary[METRIC, side]["qcs"], "none")
                self.assertEqual(summary[METRIC, side]["value"], "none")
            self.assertNotEqual(summary["pu21-ssim", "pair"]["qcs"], "none")

    def test_wide_bounds(self):
        with Worker("none") as w:
            r = sequence(w, 12, 12, 5, image, transfers=("pq", "pq"), metrics="psnr",
                         ranges="psnr:-1e308:1e308")
            # Four finite values at ~50% and one perfect frame at 100%.
            self.assertAlmostEqual(float(summaries(r)["psnr", "pair"]["qcs"]), 60)

    def test_malformed_sequence(self):
        begin = begin_sequence(1, 12, 12, 30)
        for settings in (b"qcs=on ranges=none mos-left-height=720",
                         b"qcs=off ranges=none mos-right-height=2160 mos-left-height=0",
                         b"qcs=on ranges=none mos-right-height=2160 mos-left-height=2147483648",
                         b"qcs=off ranges=cvqa-hdr-nr:0:1", b"qcs=bad ranges=none", b"qcs=on ranges=psnr:1:2",
                         b"qcs=on ranges=cvqa-hdr-nr:10:0", b"qcs=on ranges=cvqa-hdr-nr:nan:3"):
            result = subprocess.run([BIN, "--frame-ipc-worker"], input=begin.replace(b"qcs=on ranges=none", settings),
                                    env={**os.environ, "PIXVQA_LEARNED_CONFIG": "none"},
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b" ACCEPT ", result.stdout)
            self.assertNotIn(b" DONE ", result.stdout)


if __name__ == "__main__":
    unittest.main()
