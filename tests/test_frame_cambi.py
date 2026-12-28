"""No-reference banding on the actual worker. No weights or display needed."""
from contextlib import ExitStack
from functools import lru_cache
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from frame_cvqa import BIN, ROOT, Worker, mock_config
from frame_sequence import begin_sequence, sequence
import hlg_reference as bt

sys.path.insert(0, str(ROOT / "scripts"))
import test_cambi_numeric as cli

W, H = 480, 270


def ramp(index, width=W):
    # Repeated worst frames test the tie rule. The colored ramp crosses
    # the HLG knee and distinguishes luminance-dependent rendering from
    # applying a transfer curve to luma.
    step = (128, 256, 64, 256)[index]
    for x in range(width):
        y = 9500 + (30000*x//(width-1))//step*step
        yield y, y+2160, y//2+2900


@lru_cache(None)
def as_pq(rgb, peak):
    return tuple(bt.pq(v) for v in bt.display(rgb, peak, bt.gamma(peak)))


def packed(row, height=H, depth=16):
    fmt = "<HHH" if depth == 16 else "BBB"
    return b"".join(struct.pack(fmt, *rgb) for rgb in row) * height


def standalone(folder, rows, hdr, depth):
    # Independently quantize the rendered RGB. CAMBI ignores chroma.
    path = Path(folder) / "luma.yuv"
    bits = 8 if depth == 8 else 10
    kr, kb = (2627, 593) if hdr else (2126, 722)
    scale = 1 << (bits - 8)
    d = 10000 * ((1 << depth) - 1)
    with path.open("wb") as stream:
        for row in rows:
            y = (kr*r + (10000-kr-kb)*g + kb*b for r, g, b in row)
            values = [16*scale + (219*scale*v + d//2)//d for v in y]
            stream.write(struct.pack(f"<{W}{'B' if bits == 8 else 'H'}", *values) * H)
            stream.write((b"\x80" if bits == 8 else b"\x00\x02") * (W*H//2))
    eotf = "pq" if hdr else "bt1886"
    result = cli.run([BIN, "--metrics", "cambi", "-t", path, "-s", f"{W}x{H}", "-f", f"420p:{bits}",
                      "--device", "cpu", "--cambi-eotf", eotf, "-v", "1"])
    return cli.parse(result, n=len(rows), eotf=eotf)[0]


def rows(records, op, side):
    return [r for r in records if r["op"] == op and r.get("metric") == "cambi" and r["side"] == side]


class Cambi(unittest.TestCase):
    def test_capability(self):
        with Worker("none") as w:
            metrics = w.ready["metrics"].split(",")
            self.assertEqual("vmaf" in metrics, "cambi" in metrics)
            self.assertNotIn("cambi", w.ready["qcs"].split(","))
            if "cambi" not in metrics:
                r = w.frame(W, H, b"", b"", metrics="cambi", sides="left")
                self.assertEqual(r[0]["reason"], "libvmaf-unavailable")
                self.assertEqual(r[-1]["status"], "unavailable")
        request = begin_sequence(1, W, H, 3, metrics="cambi", ranges="cambi:0:10")
        result = subprocess.run([BIN, "--frame-ipc-worker"], input=request, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"invalid QCS metric", result.stderr)

    def worker(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        w = stack.enter_context(Worker("none"))
        if "cambi" not in w.ready["metrics"].split(","):
            self.skipTest("build without pinned libvmaf")
        return w

    def test_hlg_matches_independent_pq(self):
        w = self.worker()
        source = [packed(ramp(i)) for i in range(4)]
        results = []
        for peak in (1000, 600):
            converted = [[as_pq(rgb, peak) for rgb in ramp(i)] for i in range(4)]
            pq = [packed(row) for row in converted]
            options = dict(metrics="cambi", levels=(f"1:100:{peak}:{bt.gamma(peak)}", "1:100:1000:1.2"))
            frame = w.frame(W, H, source[0], pq[0], **options)
            self.assertEqual(frame[-1]["status"], "ok")
            self.assertEqual(rows(frame, "SCORE", "left")[0]["value"], rows(frame, "SCORE", "right")[0]["value"])
            traces = []
            for mode in ("buffer", "capture"):
                r = sequence(w, W, H, 4, lambda i, side: (source if side == "left" else pq)[i],
                             mode=mode, fps=(0, 1), **options)
                self.assertEqual(r[-1]["status"], "ok")
                self.assertEqual(r[0]["depth"], "10")
                for side, trc in (("left", "hlg"), ("right", "pq")):
                    s, = rows(r, "SUMMARY", side)
                    trace = rows(r, "SCORE", side)
                    self.assertTrue(all((t["source"], t["effective"]) == (trc, "pq") for t in trace))
                    scores = [float(t["value"]) for t in trace]
                    self.assertEqual(len(scores), 4)
                    self.assertGreater(max(scores)-min(scores), 1)
                    self.assertEqual(int(s["worst-index"]), scores.index(max(scores)))
                    self.assertEqual(float(s["minimum"]), min(scores))
                    self.assertAlmostEqual(float(s["value"]), math.fsum(scores)/4)
                    self.assertEqual(s["qcs-reason"], "not-applicable")
                    self.assertTrue(all(s[k] == "none" for k in ("lower", "upper", "qcs")))
                    traces.append(scores)
            self.assertTrue(all(t == traces[0] for t in traces))
            self.assertEqual(traces[0][0], float(rows(frame, "SCORE", "left")[0]["value"]))
            if os.environ.get("PIXVQA_FRAME_WORKER_ONLY") != "ON":
                with tempfile.TemporaryDirectory() as tmp:
                    expected = standalone(tmp, converted, True, 16)
                for actual, ref in zip(traces[0], expected):
                    self.assertAlmostEqual(actual, ref, delta=1e-6)
            results.append(traces[0])
        self.assertNotEqual(*results)

    def test_independent_crops_and_reuse(self):
        w = self.worker()
        pixels = packed(ramp(1))
        options = dict(metrics="cambi", rects=("0:0:215:216", "3:1:317:243"))
        r = w.frame(W, H, pixels, pixels, **options)
        self.assertEqual(r[-1]["status"], "partial")
        self.assertEqual(rows(r, "SKIP", "left")[0]["reason"], "cambi-needs-216x216")
        plan, = [item for item in r if item["op"] == "ACCEPT"]
        self.assertEqual((plan["left-region"], plan["right-region"], plan["cambi-sides"]),
                         ("0:0:0:0", "3:1:317:243", "right"))
        expected = rows(r, "SCORE", "right")[0]["value"]
        options.update(sides="right", metrics="pu21-psnr,cambi", roi="5:2:340:238")
        for cancel in (1, None):
            r = sequence(w, W, H, 2, lambda i, side: pixels, cancel=cancel, **options)
            self.assertEqual(r[-1]["status"], "cancelled" if cancel else "ok")
            self.assertEqual([x["value"] for x in rows(r, "SCORE", "right")], [expected]*(cancel or 2))
            self.assertFalse(rows(r, "SCORE", "left"))
        s = next(item for item in r if item["op"] == "SUMMARY" and item["metric"] == "pu21-psnr")
        self.assertNotEqual(s["qcs"], "none")

    def test_cvqa_midpoints_do_not_subsample_cambi(self):
        with tempfile.TemporaryDirectory() as tmp, Worker(mock_config(tmp)) as w:
            if "cambi" not in w.ready["metrics"].split(","):
                self.skipTest("build without pinned libvmaf")
            pixels = packed(ramp(1))
            for mode in ("buffer", "capture"):
                r = sequence(w, W, H, 7, lambda i, side: pixels, mode=mode, metrics="cvqa-hdr-nr,cambi",
                             fps=(3, 1), sides="right")
                self.assertEqual(r[-1]["status"], "ok")
                self.assertEqual([int(x["index"]) for x in rows(r, "SCORE", "right")], list(range(7)))
                cvqa = [x for x in r if x.get("metric") == "cvqa-hdr-nr" and x["op"] == "SCORE"]
                self.assertEqual([int(x["index"]) for x in cvqa], [1, 4])
                self.assertEqual([x["metric"] for x in r if x["op"] == "SUMMARY"], ["cambi", "cvqa-hdr-nr"])

    def test_sdr(self):
        w = self.worker()
        for depth in (8, 16):
            ramps = [[tuple(c//257 if depth == 8 else c for c in rgb) for rgb in ramp(i)] for i in range(3)]
            r = sequence(w, W, H, 3, lambda i, side: packed(ramps[i], depth=depth), metrics="cambi",
                         sides="left", transfers=("bt709", "bt709"), depth=depth, qcs="off")
            self.assertEqual(r[-1]["status"], "ok")
            trace = rows(r, "SCORE", "left")
            self.assertEqual(r[0]["depth"], "8" if depth == 8 else "10")
            self.assertEqual([x["effective"] for x in trace], ["bt1886"]*3)
            if os.environ.get("PIXVQA_FRAME_WORKER_ONLY") != "ON":
                with tempfile.TemporaryDirectory() as tmp:
                    expected = standalone(tmp, ramps, False, depth)
                for sample, ref in zip(trace, expected):
                    self.assertAlmostEqual(float(sample["value"]), ref, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
