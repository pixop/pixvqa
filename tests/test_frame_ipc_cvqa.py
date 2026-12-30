"""Ordinary CI uses the native coordinator and a tiny private backend fixture."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from frame_cvqa import BIN, METRIC, ROOT, Worker, crop, mock_config, request
from test_frame_ipc import QUIT, begin, end, header

sys.path.insert(0, str(ROOT / 'python'))
from pixvqa_cvqahdr import adapter, frame_ipc
from pixvqa_frame import FrameError


class FrameModelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="PixVQA NR Å 日本 ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = mock_config(self.root)
        self.a = bytes(range(192))
        self.b = self.a[::-1]

    def run_sdr(self, worker, **opts):
        return worker.frame(8, 8, self.a, self.b, ("bt709", "bt709"), depth=8, **opts)

    def test_bad_config_reported_once_and_native_still_works(self):
        self.config.write_text("[learned]\nbogus_option = 'bad'\n", encoding="utf-8")
        preload = b"FIPC/3 PRELOAD id=0 metric=cvqa-hdr-nr device=cpu threads=1 nr-sides=both\n"
        data = preload + begin(size=8) + header(size=8) + self.a + self.b + end() + QUIT
        result = subprocess.run([BIN, "--frame-ipc-worker"], input=data, capture_output=True, check=True,
                                env={**os.environ, "PIXVQA_LEARNED_CONFIG": str(self.config)}, timeout=5)
        self.assertEqual(result.stderr.count(b"unknown key learned.bogus_option"), 1, result.stderr)
        self.assertIn(b"reason=invalid-learned-config", result.stdout)
        self.assertIn(b"metric=psnr side=pair value=", result.stdout)
        self.assertIn(b"status=ok", result.stdout)

    def test_preload_reuse_swaps_and_sides(self):
        with Worker(self.config) as worker:
            self.assertNotIn("unconfigured", worker.metrics[METRIC]["flags"])
            self.assertIn("estimate", worker.metrics[METRIC]["flags"])
            preload = worker.preload()
            self.assertEqual((preload["warm"], preload["fallback"]), ("no", "none"))
            auto = worker.preload("auto")
            self.assertEqual((auto["warm"], auto["fallback"]), ("yes", "no-accelerator"))
            for side in ("left", "right", "both"):
                result = self.run_sdr(worker, sides=side)
                self.assertEqual(result[0]["warm"], "yes")
                self.assertEqual(next(r["next"] for r in result if r["op"] == "ACCEPT"), side)
                self.assertEqual([r["side"] for r in result if r["op"] == "PLAN"],
                                 ["left", "right"] if side == "both" else [side])
                self.assertEqual(result[-1]["status"], "ok")
            result = worker.frame(8, 8, self.b, self.a, ("srgb", "srgb"), depth=8)
            self.assertEqual([r["side"] for r in result if r["op"] == "SCORE"], ["left", "right"])
            self.assertEqual([r["raw"] for r in result if r["op"] == "SCORE"], [str(191/255), "0.0"])
        self.assertEqual(len((self.root / "loads").read_text().splitlines()), 1)
        for i, expected in enumerate((self.a, self.b, self.a, self.b, self.b, self.a)):
            self.assertEqual((self.root / f"{i}.rgb").read_bytes(), expected)

    def test_mixed_regions_and_missing_overlap(self):
        with Worker(self.config) as worker:
            rects = ("0:1:4:5", "4:4:4:4")
            result = self.run_sdr(worker, metrics=METRIC+",psnr", rects=rects, roi="2:2:4:4")
            self.assertEqual(next(r["next"] for r in result if r["op"] == "ACCEPT"), "both")
            self.assertEqual([r["side"] for r in result if r["op"] == "PLAN"], ["pair", "left", "right"])
            reference = next(r["value"] for r in result if r["op"] == "SCORE" and r["metric"] == "psnr")
            for i, data in enumerate((self.a, self.b)):
                self.assertEqual((self.root / f"{i}.rgb").read_bytes(), crop(data, 8, 3, rects[i]))
            alone = self.run_sdr(worker, metrics="psnr,"+METRIC, rects=("0:0:0:0",)*2, roi="2:2:4:4")
            self.assertEqual(next(r["value"] for r in alone if r["op"] == "SCORE"), reference)
            partial = self.run_sdr(worker, metrics="psnr,"+METRIC, roi="0:0:0:0", rects=("0:0:0:0", rects[1]))
            self.assertEqual([r["reason"] for r in partial if r["op"] == "SKIP"],
                             ["no-overlapping-content", "no-visible-content"])
            self.assertEqual(partial[-3]["side"], "right")
            self.assertEqual(partial[-1]["status"], "partial")

    def test_hlg_pq_rendered_rgb8(self):
        rows = (ROOT / "tests/fixtures/hlg_pq.tsv").read_text().splitlines()[1:]
        with Worker(self.config) as worker:
            for i in range(0, len(rows), 12):
                block = [r.split() for r in rows[i:i+12]]
                level = f"2:203:{block[0][0]}:{block[0][1]}"
                hlg = b"".join(struct.pack("<HHH", *map(int, r[2:5])) for r in block)
                pq = b"".join(struct.pack("<HHH", *map(int, r[-3:])) for r in block)
                expected = bytes((int(code)+128)//257 for r in block for code in r[-3:])
                result = worker.frame(12, 1, hlg, pq, levels=(level, level), metrics="pu21-psnr,"+METRIC)
                self.assertEqual(result[-1]["status"], "ok")
                self.assertEqual([(r["side"], r["effective"]) for r in result if r["op"] == "PLAN" and r["metric"] == METRIC],
                                 [("left", "pq"), ("right", "pq")])
                self.assertEqual((self.root / f"{i//6}.rgb").read_bytes(), expected, level)
                self.assertEqual((self.root / f"{i//6+1}.rgb").read_bytes(), expected, level)

    def test_hlg_shared_render_requires_same_region(self):
        # Same dimensions with a horizontal shift must still use each NR crop.
        a = self.a * 2
        b = self.b * 2
        roi, shifted = "1:2:5:4", "2:2:5:4"
        with Worker(self.config) as worker:
            def process(metrics, rects):
                reply = worker.frame(8, 8, a, b, ("hlg", "hlg"), metrics=metrics, rects=rects, roi=roi)
                self.assertEqual(reply[-1]["status"], "ok")
                return [r["value"] for r in reply if r["op"] == "SCORE" and r["side"] == "pair"]

            both = "pu21-psnr,psnr," + METRIC
            paired = process(both, (roi, roi))
            self.assertEqual(len(paired), 2)
            self.assertEqual(process(both, (shifted, roi)), paired)
            self.assertEqual(process(both, (roi, shifted)), paired)
            process(METRIC, (shifted, shifted))
        images = [(self.root / f"{i}.rgb").read_bytes() for i in range(8)]
        self.assertNotEqual(images[0], images[6])
        self.assertNotEqual(images[1], images[7])
        self.assertEqual(images[2:6], [images[6], images[1], images[0], images[7]])

    def test_unscorable_side_and_mixed_domains(self):
        with Worker(self.config) as worker:
            for trc, reason in (("unknown", "unsupported-transfer"), ("bt709", "mixed-sdr-hdr-use-builtin")):
                result = worker.frame(8, 8, self.a*2, self.b*2, (trc, "hlg"), metrics="pu21-psnr,"+METRIC)
                self.assertEqual(result[0]["reason"], reason)
                scores = [r["side"] for r in result if r["op"] == "SCORE"]
                self.assertEqual(scores, ["right"] if trc == "unknown" else ["left", "right"])
                self.assertEqual(result[-1]["status"], "partial")
            too_wide = worker.frame(33, 1, b"", b"", rects=("0:0:33:1", "0:0:0:0"))
            self.assertEqual(too_wide[0]["reason"], "extreme-aspect-ratio")
            self.assertEqual(too_wide[-1]["status"], "unavailable")

    def test_explicit_cpu_cannot_hide_cuda_from_auto(self):
        with Worker(self.config, TEST_BACKEND="auto-cuda") as worker:
            for requested, effective, warm in (("cpu", "cpu", "no"), ("auto", "cuda", "no"),
                                               ("cpu", "cpu", "yes"), ("auto", "cuda", "yes")):
                info = worker.preload(requested)
                self.assertEqual((info["device"], info["warm"]), (effective, warm))
                self.assertNotIn("auto-reuse", info)

    def test_mps_session_does_not_replace_cpu_or_change_auto(self):
        with Worker(self.config, TEST_BACKEND="accelerators") as worker:
            for requested, effective, warm in (("mps", "mps", "no"), ("auto", "cpu", "no"),
                                               ("mps", "mps", "yes"), ("cpu", "cpu", "yes"),
                                               ("gpu", "cuda", "no"), ("cuda", "cuda", "yes"),
                                               ("auto", "cuda", "yes")):
                info = worker.preload(requested)
                self.assertEqual((info["device"], info["warm"]), (effective, warm))
            info = self.run_sdr(worker, device="mps")[0]
            self.assertEqual((info["device"], info["warm"], info["fallback"]), ("mps", "yes", "none"))

    def test_mps_requires_explicit_request_and_no_fallback(self):
        for mode, requested in (("wrong-mps", "auto"), ("wrong-mps", "gpu"), ("mps-fallback", "mps")):
            with Worker(self.config, TEST_BACKEND=mode) as worker:
                self.assertEqual(worker.preload(requested)["reason"], "backend-start-failed")

    def test_setup_errors_and_no_implicit_gpu_fallback(self):
        for config, device, reason in (("none", "auto", "cvqa-not-configured"),
                                       (self.config, "mps", "backend-start-failed"),
                                       (self.config, "cuda", "backend-start-failed")):
            with Worker(config) as worker:
                result = self.run_sdr(worker, metrics="psnr,"+METRIC, device=device)
                self.assertEqual([r["reason"] for r in result if r["op"] == "SKIP"], [reason, reason])
                self.assertEqual(result[-3]["metric"], "psnr")
                self.assertEqual(result[-1]["status"], "partial")
        (self.root / "NR_HDR_VQA.pth").unlink()
        with Worker(self.config) as worker:
            self.assertIn("unconfigured", worker.metrics[METRIC]["flags"])
            self.assertEqual(worker.preload()["reason"], "missing-checkpoint")

    def test_failed_backend_preserves_other_scores(self):
        for mode, reason in (("fail", "checkpoint-mismatch"), ("oom", "out-of-memory"),
                             ("crash", "backend-exited"), ("nan", "backend-exited")):
            with Worker(self.config, TEST_BACKEND=mode) as worker:
                result = self.run_sdr(worker, metrics="psnr,"+METRIC)
                self.assertEqual(next(r["reason"] for r in result if r.get("side") == "left" and "reason" in r), reason)
                self.assertEqual(next(r["metric"] for r in result if r["op"] == "SCORE"), "psnr")
                if mode == "oom":
                    self.assertEqual(result[-3]["side"], "right")
                    self.assertEqual(result[-3]["op"], "SCORE")
                self.assertEqual(result[-1]["status"], "partial")
                self.assertEqual(self.run_sdr(worker)[-1]["status"], "ok" if mode == "oom" else
                                 "unavailable" if mode == "fail" else "partial")

    def test_runtime_diagnostics(self):
        missing = adapter.PreflightError("could not import upstream NR implementation")
        missing.__cause__ = ModuleNotFoundError("open_clip")
        with mock.patch("sys.stderr"):
            self.assertEqual(frame_ipc.failure(missing), "missing-runtime")
            self.assertEqual(frame_ipc.failure(MemoryError()), "out-of-memory")
            self.assertEqual(frame_ipc.failure(NotImplementedError()), "unsupported-operator")
            self.assertEqual(frame_ipc.failure(RuntimeError("operator torchvision::nms does not exist")),
                             "unsupported-operator")

    def test_only_bounded_model_codes_reach_the_pipe(self):
        with mock.patch("sys.stderr"):
            foreign = RuntimeError("opaque")
            foreign.reason = "not-a-pixvqa-code"
            self.assertEqual(frame_ipc.failure(foreign), "inference-failed")
            for code in ("", "none", "a" * 81, "bad field", "bad\nline", "måling", None):
                self.assertEqual(frame_ipc.failure(FrameError(code, "details")), "inference-failed")
            self.assertEqual(frame_ipc.failure(FrameError("checkpoint-mismatch", "details")), "checkpoint-mismatch")

        # UnicodeDecodeError.reason is free-form prose, including spaces.
        script = self.root / "pixvqa_cvqahdr" / "frame_ipc.py"
        script.write_text(f"""import sys
sys.path.insert(0, {str(ROOT / 'python')!r})
from pixvqa_frame import run, failure

def serve(args, source, reply):
    try:
        bytes([255]).decode("utf-8")
    except UnicodeDecodeError as exc:
        reply("ERROR", reason=failure(exc))

run(serve, "test", profile=True)
""", encoding="utf-8")
        with Worker(self.config) as worker:
            self.assertEqual(worker.preload()["reason"], "inference-failed")
            self.assertEqual(self.run_sdr(worker, metrics="psnr,"+METRIC)[-1]["status"], "partial")

    def test_assets_rejected_before_model_import(self):
        def inspect():
            return adapter.inspect_assets(str(self.root), str(self.root / "NR_HDR_VQA.pth"),
                                          str(self.root / "NR_HDR_VQA.npy"), pinned=True)

        with mock.patch.object(adapter, "verify_upstream", return_value={"commit_verified": False}):
            with self.assertRaisesRegex(adapter.AssetError, "expected CompressedVQA-HDR"):
                inspect()
        with mock.patch.object(adapter, "verify_upstream", return_value={"commit_verified": True}), \
                mock.patch.object(adapter.subprocess, "run") as diff:
            diff.return_value.returncode = 1
            with self.assertRaisesRegex(adapter.AssetError, "local modifications"):
                inspect()
            diff.return_value.returncode = 0
            with self.assertRaisesRegex(adapter.AssetError, "checkpoint SHA"):
                inspect()
            with mock.patch.object(adapter, "PINNED_CHECKPOINT_SHA256",
                                   adapter.sha256(str(self.root / "NR_HDR_VQA.pth"))):
                with self.assertRaisesRegex(adapter.AssetError, "profile SHA"):
                    inspect()

    def test_cancel_before_payload_and_retry(self):
        with Worker(self.config) as worker:
            worker.job += 1
            worker.write(request(1, 8, 8, ("hlg", "pq")))
            worker.read("MODEL")
            worker.read("PLAN")
            worker.read("PLAN")
            worker.read("ACCEPT")
            worker.write(b"FIPC/3 CANCEL id=1\n")
            self.assertEqual(worker.read("DONE")["status"], "cancelled")
            self.assertEqual(self.run_sdr(worker)[0]["warm"], "yes")

    def test_legacy_backend_restarts_only_for_changed_budget(self):
        with Worker(self.config) as worker:
            self.assertEqual(worker.preload(threads=4)["warm"], "no")
            for threads, warm in ((4, "yes"), (2, "no"), (2, "yes"), (0, "no")):
                self.assertEqual(self.run_sdr(worker, threads=threads)[0]["warm"], warm)

    def test_idle_eviction(self):
        with Worker(self.config, PIXVQA_FRAME_IDLE_SECONDS="1") as worker:
            self.assertEqual(worker.preload()["op"], "MODEL")
            time.sleep(1.3)
            self.assertEqual(self.run_sdr(worker)[0]["warm"], "no")
            self.assertEqual(len((self.root / "loads").read_text().splitlines()), 2)

    def test_invalid_framing(self):
        begin = request(1, 8, 8, ("hlg", "pq"), sides="left")
        for data in (begin.replace(b"sides=left", b"sides=none"), begin.replace(b"width=8", b"width=0"),
                     begin.replace(b"left-nr=0:0", b"left-nr=1:0"), begin + header(size=8)):
            result = subprocess.run([BIN, "--frame-ipc-worker"], input=data,
                                    env={**os.environ, "PIXVQA_LEARNED_CONFIG": str(self.config)},
                                    capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertNotIn(b" SCORE ", result.stdout)


if __name__ == "__main__":
    unittest.main()
