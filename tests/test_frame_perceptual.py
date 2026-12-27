"""Perceptual model negotiation and stream lifetime without ML dependencies."""
from pathlib import Path
import sys
import tempfile
import unittest

from frame_cvqa import Worker
from frame_sequence import sequence

BACKEND = r"""
import os
from pathlib import Path
import sys

sys.stdout.reconfigure(newline="\n")
chip = Path(__file__).parent.name == "pixvqa_hdr_chipqa"
stats = "rss=4096 allocated=0 reserved=0"
assets = " checkpoint=" + "a"*64 + " scaler=" + "b"*64 if chip else ""
print("FIPC/3 LOADED device=cpu fallback=none revision=" + "c"*40 + assets + " " + stats, flush=True)
data = sys.stdin.buffer
count = 0
for line in iter(data.readline, b""):
    op, *args = line.decode().split()
    if op == "RESET":
        count = 0
    elif op == "START":
        assert count == 0
        if chip:
            width, height, bits, color = args
            size = int(width)*int(height)*3
        else:
            display, width, height, depth, num, den = args
            size = int(width)*int(height)*6*(int(depth)//8)
    elif op in ("PAIR", "YUV"):
        assert op == ("YUV" if chip else "PAIR")
        assert len(data.read(size)) == size
        count += 1
    elif op == "FINISH":
        assert count == int(args[0])
        if not chip:
            values = [str(9-i) for i in range(count)]
            if os.environ.get("TEST_BAD_TRACE"):
                values.pop()
            print("FIPC/3 LOGITS offset=0 values=" + ",".join(values))
        print("FIPC/3 VALUE value=" + ("117.5" if chip else "6.25") + " " + stats, flush=True)
        continue
    else:
        raise ValueError(op)
    print("FIPC/3 OK", flush=True)
"""


def image(i, side):
    return bytes([i + (side == "right")]) * (64 * 64 * 6)


def records(items, op, metric=None):
    return [r for r in items if r["op"] == op and (metric is None or r["metric"] == metric)]


class Perceptual(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for package in ("pixvqa_cvvdp", "pixvqa_hdr_chipqa"):
            folder = root / "scripts" / package
            folder.mkdir(parents=True)
            (folder / "frame_ipc.py").write_text(BACKEND, encoding="utf-8")
        (root / "repo").mkdir()
        (root / "repo" / "hdr_chipqa.py").touch()
        self.config = root / "test.toml"
        self.config.write_text(f"""[learned]
adapter_path = 'scripts'
[cvvdp]
python = '{sys.executable}'
[hdr-chipqa]
feature_python = '{sys.executable}'
inference_python = '{sys.executable}'
repository = 'repo'
""", encoding="utf-8")

    def test_preload_and_reset(self):
        with Worker(self.config) as w:
            self.assertIn("cvvdp", w.ready["qcs"].split(","))
            self.assertNotIn("hdr-chipqa", w.ready["qcs"].split(","))
            w.write(b"FIPC/3 PRELOAD id=0 metric=cvvdp device=cpu threads=1\n")
            self.assertEqual(w.read("CVVDP")["warm"], "no")
            aborted = sequence(w, 64, 64, 6, image, mode="capture", metrics="cvvdp,hdr-chipqa", cancel=3)
            self.assertEqual(aborted[-1]["status"], "cancelled")
            for mode in ("buffer", "capture"):
                result = sequence(w, 64, 64, 6, image, metrics="cvvdp,hdr-chipqa", mode=mode,
                                  ranges="cvvdp:5:9", roi="1:2:33:29", sides="right")
                self.assertEqual(records(result, "CVVDP")[0]["warm"], "yes")
                self.assertEqual(records(result, "ACCEPT")[0]["chip-sides"], "right")
                pooled, = records(result, "POOLED", "hdr-chipqa")
                self.assertEqual((pooled["side"], pooled["value"], pooled["samples"]), ("right", "117.5", "6"))
                self.assertNotIn("qcs", pooled)
                self.assertFalse(records(result, "SCORE", "hdr-chipqa"))
                summary, = records(result, "SUMMARY", "cvvdp")
                self.assertEqual((summary["worst-index"], summary["value"]), ("5", "6.25"))
                self.assertAlmostEqual(float(summary["qcs"]), 100 * 2.5/6)
                self.assertEqual(result[-1]["status"], "ok")

    def test_displays(self):
        with Worker(self.config) as w:
            for a, b, expected in (("hlg", "hlg", "standard_hdr_hlg"), ("hlg", "pq", "standard_hdr_pq"),
                                   ("pq", "hlg", "standard_hdr_pq"), ("pq", "pq", "standard_hdr_pq"),
                                   ("bt709", "bt709", "standard_fhd")):
                result = sequence(w, 64, 64, 2, image, transfers=(a, b), metrics="cvvdp")
                self.assertEqual(records(result, "CVVDP")[0]["display"], expected)
            result = sequence(w, 64, 64, 2, image, transfers=("hlg", "hlg"), metrics="cvvdp",
                              levels=("1:100:600:1.1", "1:100:1000:1.2"))
            self.assertEqual(records(result, "CVVDP")[0]["display"], "standard_hdr_pq")
            for opts, reason in ((dict(cvvdp_display="standard_hdr_hlg"), "incompatible-cvvdp-display"),
                                 (dict(roi="0:0:15:32"), "cvvdp-needs-16x16"),
                                 (dict(fps=(0, 1)), "unknown-cadence"),
                                 (dict(fps=(1001, 1)), "unsupported-cadence")):
                result = sequence(w, 64, 64, 2, image, metrics="cvvdp", **opts)
                self.assertEqual(records(result, "SKIP")[0]["reason"], reason)

    def test_missing_models_and_invalid_trace_are_local(self):
        with Worker("none") as w:
            result = sequence(w, 64, 64, 5, image, metrics="cvvdp,pu21-psnr,hdr-chipqa")
            self.assertEqual(len(records(result, "SKIP")), 3)
            self.assertEqual(len(records(result, "SCORE", "pu21-psnr")), 5)
            self.assertEqual(result[-1]["status"], "partial")
        with Worker(self.config, TEST_BAD_TRACE="1") as w:
            result = sequence(w, 64, 64, 3, image, metrics="cvvdp,pu21-psnr")
            self.assertEqual(len(records(result, "ERROR", "cvvdp")), 3)
            self.assertEqual(len(records(result, "SCORE", "pu21-psnr")), 3)
            self.assertEqual(result[-1]["status"], "partial")

    def test_unknown_length_and_cadence(self):
        with Worker(self.config) as w:
            short = sequence(w, 64, 64, 4, image, metrics="hdr-chipqa", mode="capture")
            self.assertEqual([r["reason"] for r in records(short, "POOLED")], ["need-five-frames"]*2)
            result = sequence(w, 64, 64, 5, image, metrics="cvvdp,hdr-chipqa",
                              timestamps=[0, 33333, 66667, 100000, 200000])
            self.assertEqual([r["reason"] for r in records(result, "POOLED")], ["irregular-cadence"]*2)
            self.assertEqual(records(result, "SUMMARY")[0]["reason"], "irregular-cadence")
            result = sequence(w, 64, 64, 5, image, metrics="hdr-chipqa", rects=("0:0:64:64", "0:0:63:64"))
            self.assertEqual(records(result, "SKIP")[0]["reason"], "requires-even-dimensions")
            self.assertEqual(records(result, "POOLED")[0]["side"], "left")

    def test_vmaf_distance_requires_matching_geometry(self):
        with Worker("none") as w:
            if "vmaf" not in w.ready["metrics"].split(","):
                self.skipTest("build without VMAF")
            for size, distance in ((1, "1.5h"), (2, "5h")):
                result = sequence(w, 1920 * size, 1080 * size, 2, image, metrics="vmaf", vmaf_distance=distance)
                self.assertEqual(records(result, "SKIP")[0]["reason"], "vmaf-distance-for-resolution")


if __name__ == "__main__":
    unittest.main()
