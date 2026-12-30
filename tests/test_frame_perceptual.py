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
if not chip:
    assets = " threads=adjustable"
    budget = sys.argv[sys.argv.index("--threads")+1]
print("FIPC/3 LOADED device=cpu fallback=none revision=" + "c"*40 + assets + " " + stats, flush=True)
data = sys.stdin.buffer
count = 0
for line in iter(data.readline, b""):
    op, *args = line.decode().split()
    if op == "THREADS":
        assert not chip and count == 0
        budget, = args
    elif op == "RESET":
        count = 0
    elif op == "START":
        if os.environ.get("TEST_WRONG_ACK"):
            print("FIPC/3 VALUE value=5 " + stats, flush=True)
            continue
        assert count == 0
        if chip:
            width, height, bits, color, threads = args
            size = int(width)*int(height)*3
        else:
            display, width, height, depth, num, den = args
            if os.getenv("THREAD_LOG"):
                with open(os.environ["THREAD_LOG"], "a") as out:
                    print(budget, file=out)
            size = int(width)*int(height)*6*(int(depth)//8)
    elif op in ("PAIR", "YUV"):
        assert op == ("YUV" if chip else "PAIR")
        payload = data.read(size)
        assert len(payload) == size
        if chip and os.getenv("TEST_RIGHT_LUMA"):
            # Only the right-hand picture is half gray. The left is black.
            assert int.from_bytes(payload[:2], sys.byteorder) == 502
        if os.getenv("TEST_HLG"):
            n = int(width) * int(height)
            if chip:
                # Limited 10-bit luma from the source HLG signal, neutral U/V.
                assert payload == (502).to_bytes(2, sys.byteorder) * n + (512).to_bytes(2, sys.byteorder) * (n // 2)
            else:
                # Both sides converted to PQ (fixtures/hlg_pq.tsv, peak 1000).
                assert payload == (28940).to_bytes(2, "little") * (6 * n)
        count += 1
        if chip and count == 1 and os.getenv("CHIP_BARRIER"):
            # Neither worker acknowledges its frame until both have it.
            import time
            root = Path(os.environ["CHIP_BARRIER"])
            (root / f"{os.getpid()}.ready").write_text(threads)
            end = time.monotonic() + 5
            while len(list(root.glob("*.ready"))) != 2:
                assert time.monotonic() < end, "sides did not overlap"
                time.sleep(.01)
        if chip and count == 2 and os.getenv("CHIP_CRASH"):
            try:
                Path(os.environ["CHIP_CRASH"]).touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                sys.exit(1)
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

    def test_start_requires_ack_before_acceptance(self):
        with Worker(self.config, TEST_WRONG_ACK="yes") as w:
            result = sequence(w, 64, 64, 5, image, metrics="pu21-psnr,cvvdp")
            self.assertEqual(records(result, "SKIP", "cvvdp")[0]["reason"], "backend-exited")
            self.assertEqual(records(result, "PLAN")[0]["metric"], "pu21-psnr")
            self.assertEqual(result[-1]["status"], "partial")

    def test_device_validation_precedes_cpu_only_dispatch(self):
        with Worker(self.config) as w:
            for selection in ("hdr-chipqa", "psnr,hdr-chipqa,cambi", "cvvdp,cvqa-hdr-nr,simplevqa"):
                result = sequence(w, 64, 64, 5, None, metrics=selection, sides="left",
                                  transfers=("bt709", "bt709"), device="bogus")
                self.assertEqual(result[-1]["status"], "unavailable")
                self.assertCountEqual([(r["metric"], r["reason"]) for r in records(result, "SKIP")],
                                      [(m, "unsupported-device") for m in selection.split(",")])
                self.assertFalse(records(result, "MODEL"))
            for device in ("cpu", "auto", "mps", "gpu", "cuda"):
                result = sequence(w, 64, 64, 5, image, metrics="pu21-psnr,hdr-chipqa", device=device)
                self.assertEqual(records(result, "MODEL")[0]["device"], "cpu")
                self.assertEqual(result[-1]["status"], "ok")

    def test_warm_session_applies_each_job_budget(self):
        log = self.config.with_suffix(".threads")
        with Worker(self.config, THREAD_LOG=str(log)) as w:
            w.write(b"FIPC/3 PRELOAD id=0 metric=cvvdp device=cpu threads=4 nr-sides=none\n")
            self.assertEqual(w.read("MODEL")["warm"], "no")
            for threads in (1, 3, 3, 0):
                result = sequence(w, 64, 64, 2, image, metrics="cvvdp", threads=threads)
                self.assertEqual(records(result, "MODEL")[0]["warm"], "yes")
                self.assertEqual(result[-1]["status"], "ok")
        self.assertEqual(log.read_text().split(), ["1", "3", "3", "0"])

    def test_preload_and_reset(self):
        with Worker(self.config) as w:
            self.assertIn("cvvdp", w.qcs)
            self.assertNotIn("hdr-chipqa", w.qcs)
            w.write(b"FIPC/3 PRELOAD id=0 metric=cvvdp device=cpu threads=1 nr-sides=none\n")
            self.assertEqual(w.read("MODEL")["warm"], "no")
            aborted = sequence(w, 64, 64, 6, image, mode="capture", metrics="cvvdp,hdr-chipqa", cancel=3)
            self.assertEqual(aborted[-1]["status"], "cancelled")
            for mode in ("buffer", "capture"):
                result = sequence(w, 64, 64, 6, image, metrics="cvvdp,hdr-chipqa", mode=mode,
                                  ranges="cvvdp:5:9", roi="1:2:33:29", sides="right")
                self.assertEqual(records(result, "MODEL")[0]["warm"], "yes")
                self.assertEqual(records(result, "ACCEPT")[0]["next"], "right")
                pooled, = records(result, "SUMMARY", "hdr-chipqa")
                self.assertEqual((pooled["side"], pooled["value"], pooled["samples"]), ("right", "117.5", "0"))
                self.assertEqual(pooled["qcs-reason"], "not-applicable")
                self.assertFalse(records(result, "SCORE", "hdr-chipqa"))
                summary, = records(result, "SUMMARY", "cvvdp")
                self.assertEqual((summary["worst-index"], summary["value"]), ("5", "6.25"))
                self.assertAlmostEqual(float(summary["qcs"]), 100 * 2.5/6)
                self.assertEqual(result[-1]["status"], "ok")

    def test_reordered_metrics_and_one_rejected_side_after_cancel(self):
        def source(i, side):
            code = 32768 if side == "right" else 0
            return code.to_bytes(2, "little") * (64 * 64 * 3)

        with Worker(self.config, TEST_RIGHT_LUMA="yes") as w:
            options = dict(mode="capture", rects=("0:0:63:64", "0:0:64:64"), transfers=("pq", "pq"))
            metrics = ("cvvdp", "hdr-chipqa", "pu21-psnr")
            aborted = sequence(w, 64, 64, 6, source, metrics=",".join(metrics), cancel=3, **options)
            self.assertEqual(aborted[-1]["status"], "cancelled")
            for order in (metrics[::-1], metrics):
                result = sequence(w, 64, 64, 5, source, metrics=",".join(order), **options)
                self.assertEqual(result[-1]["status"], "partial")
                skip, = records(result, "SKIP")
                self.assertEqual((skip["metric"], skip["side"], skip["reason"]),
                                 ("hdr-chipqa", "left", "requires-even-dimensions"))
                pooled, = records(result, "SUMMARY", "hdr-chipqa")
                self.assertEqual((pooled["side"], pooled["value"], pooled["samples"]), ("right", "117.5", "0"))
                summaries = [r for r in records(result, "SUMMARY") if r["metric"] != "hdr-chipqa"]
                self.assertEqual([r["metric"] for r in summaries], [m for m in order if m != "hdr-chipqa"])
                by_name = {r["metric"]: r for r in summaries}
                self.assertEqual(by_name["cvvdp"]["value"], "6.25")
                expected = float(records(result, "SCORE", "pu21-psnr")[0]["value"])
                self.assertAlmostEqual(float(by_name["pu21-psnr"]["value"]), expected)

    def test_chip_preload_partial_reuse_and_reset(self):
        with Worker(self.config) as w:
            self.assertEqual(w.metrics["hdr-chipqa"]["model"], "cpu")
            w.write(b"FIPC/3 PRELOAD id=0 metric=hdr-chipqa device=cpu threads=1 nr-sides=right\n")
            self.assertEqual(w.read("MODEL")["warm"], "no")
            for sides, threads, warm in [("right", 1, "yes"), ("both", 4, "no"), ("both", 1, "yes")]:
                result = sequence(w, 64, 64, 7, image, mode="capture", metrics="hdr-chipqa", sides=sides, threads=threads)
                self.assertEqual(records(result, "MODEL")[0]["warm"], warm)
                self.assertEqual(result[-1]["status"], "ok")
            result = sequence(w, 64, 64, 6, image, metrics="hdr-chipqa", cancel=3)
            self.assertEqual(result[-1]["status"], "cancelled")
            result = sequence(w, 64, 64, 5, image, metrics="hdr-chipqa")
            self.assertEqual(records(result, "MODEL")[0]["warm"], "yes")
            self.assertEqual([r["side"] for r in records(result, "SUMMARY", "hdr-chipqa")], ["left", "right"])

    def test_chip_concurrent_sides_share_budget(self):
        with Worker(self.config, CHIP_BARRIER=str(self.config.parent)) as w:
            result = sequence(w, 64, 64, 5, image, metrics="hdr-chipqa", threads=5)
            self.assertEqual(result[-1]["status"], "ok")
            self.assertEqual(sorted(p.read_text() for p in self.config.parent.glob("*.ready")), ["2", "3"])

    def test_chip_worker_death_is_local(self):
        with Worker(self.config, CHIP_CRASH=str(self.config.parent / "crashed")) as w:
            for status, warm in [("partial", "no"), ("ok", "no"), ("ok", "yes")]:
                result = sequence(w, 64, 64, 5, image, metrics="pu21-psnr,hdr-chipqa")
                self.assertEqual(result[-1]["status"], status)
                self.assertEqual(records(result, "MODEL")[0]["warm"], warm)
                self.assertEqual(len(records(result, "SCORE", "pu21-psnr")), 5)
                scores = sorted(r["value"] for r in records(result, "SUMMARY", "hdr-chipqa"))
                self.assertEqual(scores, ["117.5", "none" if status == "partial" else "117.5"])

    def test_hlg_signal_and_display_pixels_in_one_job(self):
        with Worker(self.config, TEST_HLG="1") as w:
            vmaf = "vmaf" in w.available
            width, height = (1920, 1080) if vmaf else (64, 64)
            gray = (32768).to_bytes(2, "little") * (width * height * 3)
            metrics = "cvvdp,hdr-chipqa" + (",vmaf" if vmaf else "")
            result = sequence(w, width, height, 5, lambda i, side: gray, sides="left",
                              transfers=("hlg", "hlg"), metrics=metrics, cvvdp_display="standard_hdr_pq")
            self.assertEqual(result[-1]["status"], "ok", result)
            self.assertEqual(len(records(result, "SUMMARY", "hdr-chipqa")), 1)
            if vmaf:
                self.assertEqual(len(records(result, "SCORE", "vmaf")), 5)

    def test_displays(self):
        with Worker(self.config) as w:
            for a, b, expected in (("hlg", "hlg", "standard_hdr_hlg"), ("hlg", "pq", "standard_hdr_pq"),
                                   ("pq", "hlg", "standard_hdr_pq"), ("pq", "pq", "standard_hdr_pq"),
                                   ("bt709", "bt709", "standard_fhd")):
                result = sequence(w, 64, 64, 2, image, transfers=(a, b), metrics="cvvdp")
                self.assertEqual(records(result, "MODEL")[0]["text-display"], expected)
            result = sequence(w, 64, 64, 2, image, transfers=("hlg", "hlg"), metrics="cvvdp",
                              levels=("1:100:600:1.1", "1:100:1000:1.2"))
            self.assertEqual(records(result, "MODEL")[0]["text-display"], "standard_hdr_pq")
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
        with Worker(self.config) as w:
            # The mock returns 9 for its single frame and 6.25 for the pool.
            result = sequence(w, 64, 64, 1, image, metrics="cvvdp,pu21-psnr")
            self.assertEqual(records(result, "ERROR", "cvvdp")[0]["reason"], "pool-mismatch")
            self.assertEqual(len(records(result, "SCORE", "pu21-psnr")), 1)
            self.assertEqual(result[-1]["status"], "partial")
        with Worker(self.config, TEST_BAD_TRACE="1") as w:
            result = sequence(w, 64, 64, 3, image, metrics="cvvdp,pu21-psnr")
            self.assertEqual(len(records(result, "ERROR", "cvvdp")), 3)
            self.assertEqual(len(records(result, "SCORE", "pu21-psnr")), 3)
            self.assertEqual(result[-1]["status"], "partial")

    def test_unknown_length_and_cadence(self):
        with Worker(self.config) as w:
            short = sequence(w, 64, 64, 4, image, metrics="hdr-chipqa", mode="capture")
            self.assertEqual([r["reason"] for r in records(short, "SUMMARY", "hdr-chipqa")], ["need-five-frames"]*2)
            result = sequence(w, 64, 64, 5, image, metrics="cvvdp,hdr-chipqa",
                              timestamps=[0, 33333, 66667, 100000, 200000])
            self.assertEqual([r["reason"] for r in records(result, "SUMMARY", "hdr-chipqa")], ["irregular-cadence"]*2)
            self.assertEqual(records(result, "SUMMARY")[0]["reason"], "irregular-cadence")
            result = sequence(w, 64, 64, 5, image, metrics="hdr-chipqa", rects=("0:0:64:64", "0:0:63:64"))
            self.assertEqual(records(result, "SKIP")[0]["reason"], "requires-even-dimensions")
            self.assertEqual(records(result, "SUMMARY", "hdr-chipqa")[0]["side"], "left")

    def test_vmaf_distance_requires_matching_geometry(self):
        with Worker("none") as w:
            if "vmaf" not in w.available:
                self.skipTest("build without VMAF")
            for size, distance in ((1, "1.5h"), (2, "5h")):
                result = sequence(w, 1920 * size, 1080 * size, 2, image, metrics="vmaf", vmaf_distance=distance)
                self.assertEqual(records(result, "SKIP")[0]["reason"], "vmaf-distance-for-resolution")


if __name__ == "__main__":
    unittest.main()
