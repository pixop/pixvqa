"""FIPC/3.5 temporal models. No Python ML dependencies or display required."""
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

from frame_cvqa import BIN, ROOT, Worker
from frame_sequence import begin_sequence, qcs, sequence
from test_frame_ipc import begin48, end, header, QUIT, yuv420


def mono(i, side):
    a = [((j % 96 + 5*i)*241 + j//96*781) % 65536 for j in range(96*64)]
    if side == "right" and i:
        a = [v//(829*i)*(829*i) for v in a]
    return a


def packed(i, side, depth):
    return b"".join((bytes([v//257])*3 if depth == 8 else struct.pack("<HHH", v, v, v))
                    for v in mono(i, side))


class Temporal(unittest.TestCase):
    def test_domain_and_timing(self):
        def source(i, side):
            return packed(i, side, 16)

        with Worker("none") as w:
            records = sequence(w, 96, 64, 4, source, metrics="xpsnr,pu21-psnr,vmaf")
            self.assertEqual([r["reason"] for r in records if r["op"] == "SKIP"],
                             ["different-sample-domains", "vmaf-needs-1080p-or-2160p"])
            self.assertEqual(records[-2]["metric"], "pu21-psnr")
            self.assertEqual(records[-1]["status"], "partial")
            for fps, reason in [((0, 1), "unknown-cadence"), ((25, 1), "irregular-cadence")]:
                r = sequence(w, 96, 64, 4, source, fps=fps, timestamps=[0, 40000, 80000, 121000],
                             transfers=("hlg", "hlg"), metrics="psnr,xpsnr")
                self.assertEqual(r[-1]["status"], "partial")
                self.assertEqual(len([s for s in r if s["op"] == "SCORE"]), 4)
                self.assertIn(reason, [s.get("reason") for s in r if s.get("metric") == "xpsnr" and s["op"] != "PLAN"])
                self.assertEqual(next(s for s in r if s["op"] == "SUMMARY")["qcs"], "none")
            # Refuse BT.2020 constant luminance before looking for a model.
            w.job += 1
            w.write(begin_sequence(w.job, 1920, 1080, 3, metrics="vmaf").replace(b"bt2020:rgb:", b"bt2020:bt2020c:"))
            self.assertEqual(w.read("SKIP")["reason"], "requires-bt2020-hdr")
            self.assertEqual(w.read("DONE")["status"], "unavailable")

    @unittest.skipIf(os.environ.get("PIXVQA_FRAME_WORKER_ONLY") == "ON", "no file CLI")
    def test_xpsnr_vs_file(self):
        # The independent file tests cover FFmpeg's component scores. Compare
        # the service's sample-weighted YUV average and pooled distortion here.
        with tempfile.TemporaryDirectory() as tmp, Worker("none") as w:
            paths = [Path(tmp)/side for side in ("left", "right")]
            for depth in (8, 16):
                def source(i, side):
                    return packed(i, side, depth)

                for path in paths:
                    with path.open("wb") as stream:
                        for i in range(5):
                            if depth == 8:
                                stream.write(yuv420(source(i, path.name), 96))
                            else:
                                y = [64 + (876*v+32767)//65535 for v in mono(i, path.name)]
                                stream.write(struct.pack("<6144H", *y) + struct.pack("<H", 512)*12288)
                fmt = ["-s", "96x64", "-f", "420p:8" if depth == 8 else "444p:10"]
                trc = "bt709" if depth == 8 else "hlg"
                args = dict(metrics="xpsnr,psnr", transfers=(trc, trc), depth=depth, ranges="xpsnr:21:48")
                sequence(w, 96, 64, 5, source, cancel=3, **args)
                traces = []
                for fps in ((31999, 1000), (32, 1), (60000, 1001)):
                    run = subprocess.run([BIN, "--metrics", "xpsnr", "--qcs", "--fps", "%d/%d" % fps,
                                          "-r", paths[0], *fmt, "-t", paths[1], *fmt], check=True,
                                         capture_output=True, text=True, env={**os.environ, "PIXVQA_QCS_TRACE": "1"})
                    trace = [float(v) for v in re.findall(r"qcs_sample xpsnr (\S+)", run.stderr)]
                    self.assertEqual(len(trace), 5)
                    self.assertEqual(trace[0], math.inf)
                    pooled = float(re.findall(r"XPSNR y:\S+ u:\S+ v:\S+ avg:(\S+)", run.stdout)[-1])
                    traces.append(trace)
                    for mode in ("buffer", "capture"):
                        r = sequence(w, 96, 64, 5, source, mode=mode, fps=fps, **args)
                        self.assertEqual(r[-1]["status"], "ok")
                        x = [s for s in r if s.get("metric") == "xpsnr" and s["op"] != "PLAN"]
                        self.assertEqual([float(s["value"]) for s in x[:-1]], trace)
                        self.assertAlmostEqual(float(x[-1]["value"]), pooled, delta=.000051)
                        self.assertAlmostEqual(float(x[-1]["qcs"]), qcs(trace, 21, 48))
                self.assertNotEqual(traces[0], traces[1])
                self.assertEqual(traces[1], traces[2])

    def test_missing_and_mismatched_asset(self):
        with Worker("none") as w:
            if "vmaf" not in w.available:
                r = sequence(w, 1920, 1080, 2, None, metrics="vmaf")
                self.assertEqual(r[0]["reason"], "libvmaf-unavailable")
                return
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bin"/BIN.name
            path.parent.mkdir()
            shutil.copy2(BIN, path)
            assets = Path(tmp)/"share/pixvqa/model/hdr_vmaf_v1.1.8"
            assets.mkdir(parents=True)
            data = begin_sequence(1, 1920, 1080, 3, metrics="vmaf") + QUIT
            for why in ("missing-vmaf-model", "invalid-vmaf-model"):
                run = subprocess.run([path, "--frame-ipc-worker"], input=data, capture_output=True,
                                     check=True, env={**os.environ, "PIXVQA_LEARNED_CONFIG": "none"})
                self.assertIn(f"metric=vmaf side=pair reason={why}".encode(), run.stdout)
                self.assertIn(b"status=unavailable", run.stdout)
                shutil.copyfile(ROOT/"model/vmaf_v1.0.16_3d0h.json", assets/"hdr_vmaf_v1.1.8_3d0h.json")

    def test_incomplete_clock_withholds_entire_vmaf_trace(self):
        with Worker("none") as w:
            if "vmaf" not in w.available:
                self.skipTest("build without pinned libvmaf")
            records = sequence(w, 1920, 1080, 3, None, fps=(0, 1), metrics="vmaf")
            self.assertEqual(records[0]["reason"], "unknown-cadence")
            black = bytes(1920*1080*6)
            for mode in ("buffer", "capture"):
                records = sequence(w, 1920, 1080, 3, lambda i, side: black, mode=mode,
                                   transfers=("hlg", "hlg"), metrics="vmaf,psnr",
                                   timestamps=[0, 33333, 68000])
                self.assertEqual(records[-1]["status"], "partial")
                self.assertEqual([s["metric"] for s in records if s["op"] == "SCORE"], ["psnr"]*3)
                errors = [s for s in records if s["op"] == "ERROR"]
                self.assertEqual([s["reason"] for s in errors], ["irregular-cadence"]*3)
                self.assertEqual(records[-3]["samples"], "0")
                self.assertEqual(records[-3]["excluded"], "3")
                self.assertEqual(records[-3]["value"], "none")
                self.assertEqual(records[-2]["value"], "inf")

    def test_flush_one_and_boundary(self):
        with Worker("none") as w:
            if "vmaf" not in w.available:
                self.skipTest("build without pinned libvmaf")
            for fps, suffix in [((30000, 1001), ""), ((30, 1), ""), ((30001, 1000), "_hfr")]:
                r = sequence(w, 1920, 1080, 2, None, fps=fps, cancel=0, metrics="vmaf")
                self.assertEqual(r[0]["text-id"], "hdr_vmaf_v1.1.8" + suffix + "_3d0h")
                self.assertEqual(r[-1]["status"], "cancelled")
            for device in ("gpu", "cuda", "mps"):
                r = sequence(w, 1920, 1080, 2, None, cancel=0, device=device, metrics="vmaf")
                self.assertEqual(next(x for x in r if x["op"] == "MODEL")["device"], "cpu")
                self.assertEqual(r[-1]["status"], "cancelled")
            w.job += 1
            job = begin48(1920, 1080, "vmaf", job=w.job).replace(
                b"fps-num=0 fps-den=1 fps-confidence=unknown", b"fps-num=60 fps-den=1 fps-confidence=exact")
            w.write(job)
            self.assertEqual(w.read("MODEL")["text-color-dist"], "limited:bt2020:pq:bt2020nc")
            w.read("PLAN")
            w.read("ACCEPT")
            n = 1920*1080*6
            w.write(header(job=w.job, size=1).replace(b"-bytes=3", f"-bytes={n}".encode()))
            w.write(bytes(n*2))
            w.read("ACK")
            w.write(end(w.job))
            s = w.read("SCORE")
            self.assertEqual(s["index"], "0")
            self.assertTrue(math.isfinite(float(s["value"])))
            self.assertEqual(w.read("DONE")["status"], "ok")


if __name__ == "__main__":
    unittest.main()
