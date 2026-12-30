"""SimpleVQA window scheduling and FIPC job isolation without Torch."""
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest

from frame_cvqa import ROOT, Worker, mock_config
from frame_sequence import begin_sequence, qcs, sequence

sys.path.insert(0, str(ROOT / "python"))
from pixvqa_simplevqa.stream import Timeline


class FakeModel:
    def __init__(self):
        self.windows = []

    def spatial_transform(self, image):
        return image

    def motion_transform(self, image):
        return image

    def features(self, motion):
        self.windows.append(motion)
        return motion[0]

    def regress(self, batch):
        assert len(batch) <= 8 and all(key == start for key, start in batch)
        return [key for key, _ in batch]

    def pool(self, values):
        return sum(values) / len(values)


BACKEND = r'''
import os
from pathlib import Path
import sys

sys.stdout.reconfigure(newline="\n")
root = Path(__file__).parent.parent
with (root/"simple-loads").open("a") as out:
    print(os.getpid(), file=out)
mem = "rss=4096 allocated=0 reserved=0"
print("FIPC/3 LOADED device=cpu fallback=no-accelerator revision=" + "a"*40 +
      " checkpoint=" + "b"*64 + " backbone=" + "c"*64 + " " + mem, flush=True)
data = {}
source = sys.stdin.buffer
while line := source.readline():
    op, *fields = line.split()
    if op == b"START":
        assert not data
        step = int(fields[0])
        assert not fields[1:] or (step == 32 and fields[1:] == [b"fixed"])
    elif op == b"RESET":
        data.clear()
    elif op == b"RGB":
        side, index, w, h = fields
        rgb = source.read(int(w)*int(h)*3)
        if os.environ.get("FAIL_LEFT") and side == b"left":
            print("FIPC/3 ERROR reason=out-of-memory", flush=True)
            continue
        entries = data.setdefault(side, [])
        assert int(index) == len(entries)
        entries.append(rgb[0])
    elif op == b"TRACE":
        side, count = fields
        frames = data.pop(side)
        assert len(frames) == int(count)
        values = [1 + (v % 8)/2 for v in frames[:len(frames)//step*step:step]]
        for offset in range(0, len(values), 64):
            batch = values[offset:offset+64]
            fields = ",".join(map(str, batch))
            if os.environ.get("BAD_TRACE") == "nonfinite": fields = "nan"
            if os.environ.get("BAD_TRACE") == "offset": offset += 1
            print(f"FIPC/3 LOGITS offset={offset} values={fields}", flush=True)
        result = sum(values) / len(values) + (1 if os.environ.get("BAD_TRACE") == "mean" else 0)
        print(f"FIPC/3 VALUE value={result} " + mem, flush=True)
        continue
    else:
        raise ValueError(op)
    print("FIPC/3 OK", flush=True)
'''


def mock_simple(root):
    (root/"test_demo.py").touch()
    (root/"ckpts").mkdir()
    (root/"ckpts/UGC_BVQA_model.pth").touch()
    (root/"pixvqa_simplevqa").mkdir()
    (root/"pixvqa_simplevqa/frame_ipc.py").write_text(BACKEND, encoding="utf-8")


def image(i, side):
    offset = 1 if side == "left" else 4
    return b"".join(struct.pack("<HHH", 257*((i+offset+j) % 256), 257*j, 0) for j in range(12*12))


class Simple(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = mock_config(self.root)
        mock_simple(self.root)
        with self.config.open("a", encoding="utf-8") as out:
            out.write(f"[simplevqa]\nrepository = './'\npython = '{sys.executable}'\n")
        self.opts = dict(transfers=("bt709", "bt709"), metrics="simplevqa", fps=(49, 2), qcs="off")

    def test_active_models_park_while_paused(self):
        # Both backends have their response timers disarmed while a live
        # capture waits for its next pair. A timed wait at time_point::max
        # overflows on some libstdc++ builds and can starve the coordinator.
        with Worker(self.config) as worker:
            timer = threading.Timer(10, worker.p.kill)
            timer.start()
            try:
                worker.job = 1
                worker.write(begin_sequence(1, 12, 12, 0, mode="capture", fps=(25, 1),
                                            transfers=("bt709", "bt709"), metrics="cvqa-hdr-nr,simplevqa"))
                for op in ("MODEL", "PLAN", "PLAN", "MODEL", "PLAN", "PLAN", "ACCEPT"):
                    worker.read(op)
                stat = Path(f"/proc/{worker.p.pid}/stat")
                if sys.platform == "linux" and stat.exists():
                    def ticks():
                        fields = stat.read_text().rsplit(")", 1)[1].split()
                        return int(fields[11]) + int(fields[12])

                    before = ticks()
                    time.sleep(.35)
                    self.assertLess(ticks() - before, os.sysconf("SC_CLK_TCK") / 10 + 1)
                worker.write(b"FIPC/3 CANCEL id=1\n")
                self.assertEqual(worker.read("DONE")["status"], "cancelled")
            finally:
                timer.cancel()
                timer.join()

    def test_motion_windows(self):
        for step in (1, 2, 6, 24, 25, 30, 31, 32, 33, 50, 60):
            for samples in (7, 8, 9, 17):
                for tail in (0, step-1):
                    model = FakeModel()
                    timeline = Timeline(step, model)
                    count = step*samples + tail
                    for i in range(count):
                        timeline.push(i, i)
                        self.assertLessEqual(len(timeline.spatial), 32)
                        self.assertLessEqual(len(timeline.motion), 32)
                    if samples < 8:
                        with self.assertRaises(ValueError):
                            timeline.finish(count)
                        continue
                    self.assertEqual(timeline.finish(count), (samples-1)*step/2)
                    self.assertEqual(model.windows, [[min(count-1, i*step+j) for j in range(32)]
                                                     for i in range(samples)])

    def test_short_windows(self):
        for count in (1, 31, 32, 63, 64, 65, 257):
            model = FakeModel()
            timeline = Timeline(32, model, fixed=True)
            for i in range(count):
                timeline.push(i, i)
            if count < 32:
                with self.assertRaises(ValueError):
                    timeline.finish(count)
                continue
            n = count // 32
            self.assertEqual(len(timeline.logits), n)
            self.assertEqual(timeline.finish(count), (n-1)*16)
            self.assertEqual(list(timeline.logits), list(range(0, n*32, 32)))
            self.assertEqual(model.windows, [list(range(i, i+32)) for i in range(0, n*32, 32)])

    def test_step_and_qcs(self):
        opts = dict(self.opts, qcs="on", simple_step=32)
        with Worker(self.config) as w:
            for mode in ("buffer", "capture"):
                short = sequence(w, 12, 12, 31, image, mode=mode, **opts)
                self.assertEqual([s["reason"] for s in short if s["op"] in ("SKIP", "SUMMARY")],
                                 ["need-32-frames"]*2)
                for fps in (24, 30, 50, 60):
                    for n in (32, 64, 81):
                        r = sequence(w, 12, 12, n, image, mode=mode, **dict(opts, fps=(fps, 1)))
                        self.assertEqual(r[-1]["status"], "ok")
                        self.assertEqual(r[1]["step"], "32")
                        for side, base in (("left", 1.5), ("right", 3)):
                            rows = [s for s in r if s.get("side") == side and s["op"] != "PLAN"]
                            self.assertEqual([int(s["index"]) for s in rows[:-1]], list(range(0, n//32*32, 32)))
                            self.assertEqual([float(s["value"]) for s in rows], [base]*(1+n//32))
                            self.assertEqual(rows[-1]["worst-index"], "0")
                            if n < 64:
                                self.assertEqual(rows[-1]["qcs-reason"], "need-two-samples")
                                self.assertEqual(rows[-1]["qcs"], "none")
                            else:
                                self.assertEqual(float(rows[-1]["qcs"]), qcs([base, base], 1, 5))
            r = sequence(w, 12, 12, 64, image, sides="left", **dict(opts, qcs="off"))
            self.assertEqual(r[-2]["qcs-reason"], "disabled")
            self.assertEqual(r[-2]["samples"], "2")
            r = sequence(w, 12, 12, 64, image, sides="right", ranges="simplevqa:2:4", **opts)
            self.assertEqual(float(r[-2]["qcs"]), 50)
            r = sequence(w, 12, 12, 64, image, sides="right", **dict(opts, fps=(0, 1)))
            self.assertEqual(r[-2]["qcs-reason"], "unknown-cadence")
            self.assertEqual(r[-2]["samples"], "2")

    def test_native_32_has_its_own_minimum(self):
        with Worker(self.config) as w:
            opts = dict(self.opts, fps=(32, 1), sides="right")
            short = sequence(w, 12, 12, 32, image, simple_step="native", **opts)
            self.assertEqual(short[0]["reason"], "need-eight-spatial-samples")
            fixed = sequence(w, 12, 12, 32, image, simple_step=32, **opts)
            self.assertEqual(fixed[-2]["samples"], "1")
            native = sequence(w, 12, 12, 256, image, simple_step="native", **opts)
            self.assertEqual(native[-2]["samples"], "8")
            self.assertEqual(native[-2]["value"], fixed[-2]["value"])

    def test_native_trace_and_failures(self):
        with Worker(self.config) as w:
            r = sequence(w, 12, 12, 25*9+1, image, **dict(self.opts, fps=(25, 1), simple_step="native", qcs="on"))
            self.assertEqual(r[1]["step"], "25")
            left = [s for s in r if s.get("side") == "left" and s["op"] != "PLAN"]
            values = [1 + ((i + 1) % 8)/2 for i in range(0, 25*9, 25)]
            self.assertEqual([float(s["value"]) for s in left[:-1]], values)
            self.assertEqual(float(left[-1]["value"]), sum(values)/len(values))
            self.assertAlmostEqual(float(left[-1]["qcs"]), qcs(values, 1, 5))
            self.assertEqual(left[-1]["worst-index"], "175")
            # More than one private logit record per side.
            r = sequence(w, 12, 12, 67, image, **dict(self.opts, fps=(1, 1), simple_step="native"))
            self.assertEqual(r[-2]["samples"], "67")
        for fault in ("nonfinite", "offset", "mean"):
            with Worker(self.config, BAD_TRACE=fault) as w:
                r = sequence(w, 12, 12, 64, image, sides="left", simple_step=32, **self.opts)
                self.assertEqual(r[-1]["status"], "partial")
                self.assertEqual(r[-2]["value"], "none")
                self.assertEqual(r[-2]["excluded"], "2")
                self.assertFalse(any(s["op"] == "SCORE" for s in r))

    def test_scheduling_and_cancel(self):
        with Worker(self.config) as w:
            self.assertIn("simplevqa", w.qcs)
            native = dict(self.opts, simple_step="native")
            r = sequence(w, 12, 12, 191, image, **native)
            self.assertEqual(r[-1]["status"], "unavailable")
            self.assertEqual([s["reason"] for s in r[:-1]], ["need-eight-spatial-samples"]*2)
            self.assertFalse((self.root/"simple-loads").exists())
            r = sequence(w, 12, 12, 191, image, mode="capture", **native)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertEqual([s["reason"] for s in r if s["op"] == "SUMMARY"], ["need-eight-spatial-samples"]*2)
            r = sequence(w, 12, 12, 192, image, mode="capture", cancel=105, **native)
            self.assertEqual(r[-1]["status"], "cancelled")
            self.assertFalse(any(s["op"] == "SUMMARY" for s in r))

            # Discard both the completed window and the unfinished one.
            opts = dict(self.opts, simple_step=32, qcs="on", sides="right")
            aborted = sequence(w, 12, 12, 64, image, cancel=33, **opts)
            self.assertEqual(aborted[-1]["status"], "cancelled")
            self.assertFalse(any(s["op"] in ("SUMMARY", "SCORE") for s in aborted))
            retry = sequence(w, 12, 12, 64, image, **opts)
            self.assertEqual(retry[0]["warm"], "yes")
            self.assertEqual([s["index"] for s in retry if s["op"] == "SCORE"], ["0", "32"])
            self.assertEqual((float(retry[-2]["value"]), float(retry[-2]["qcs"])), (3, 50))

            for mode in ("buffer", "capture"):
                for n in (8, 9):
                    r = sequence(w, 12, 12, n*24, image, mode=mode, **native)
                    self.assertEqual(r[0]["warm"], "yes")
                    self.assertEqual(r[-1]["status"], "ok")
                    summaries = [s for s in r if s["op"] == "SUMMARY"]
                    self.assertEqual(len(summaries), 2)
                    for s, base in zip(summaries, (1.5, 3)):
                        self.assertEqual(int(s["samples"]), n)
                        self.assertEqual(s["qcs-reason"], "disabled")
                        self.assertEqual(float(s["value"]), base)
        self.assertEqual(len((self.root/"simple-loads").read_text().splitlines()), 1)

    def test_mixed_domains_and_ranges(self):
        with Worker(self.config) as w:
            for trc in ("pq", "hlg"):
                r = sequence(w, 12, 12, 192, None, metrics="simplevqa", transfers=(trc, trc))
                self.assertEqual([s["reason"] for s in r[:-1]], ["requires-sdr"]*2)
            self.assertFalse((self.root/"simple-loads").exists())
            args = dict(fps=(4, 1), metrics="simplevqa,cvqa-hdr-nr,psnr", rects=("1:1:8:8", "2:2:8:8"))
            r = sequence(w, 12, 12, 32, image, transfers=("bt709", "pq"), **args)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertIn(("right", "requires-sdr"), [(s.get("side"), s.get("reason")) for s in r])
            self.assertEqual(r[-2]["side"], "left")
            self.assertEqual(float(r[-2]["value"]), 4.0)
            r = sequence(w, 12, 12, 32, image, transfers=("bt709", "bt709"), sides="right",
                         roi="2:2:6:6", ranges="psnr:20:65", **args)
            self.assertEqual(r[-1]["status"], "ok")
            self.assertEqual([(s["metric"], s["side"]) for s in r if s["op"] == "SUMMARY"],
                             [("psnr", "pair"), ("cvqa-hdr-nr", "right"), ("simplevqa", "right")])
            self.assertEqual(r[-2]["side"], "right")
            self.assertEqual(float(r[-2]["value"]), 4.0)

    def test_partial_failure_and_bad_clock(self):
        with Worker(self.config, FAIL_LEFT="yes") as w:
            r = sequence(w, 12, 12, 192, image, simple_step="native", **self.opts)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertEqual(next(x for x in r if x["op"] == "SUMMARY")["reason"], "out-of-memory")
            self.assertEqual(r[-2]["reason"], "none")
            trace = sequence(w, 12, 12, 64, image, **dict(self.opts, simple_step=32, qcs="on"))
            self.assertEqual(trace[-1]["status"], "partial")
            left = [s for s in trace if s.get("side") == "left" and s["op"] != "PLAN"]
            self.assertEqual([s["op"] for s in left], ["ERROR", "ERROR", "SUMMARY"])
            self.assertEqual(left[-1]["reason"], "out-of-memory")
            right = [s for s in trace if s.get("side") == "right" and s["op"] != "PLAN"]
            self.assertEqual([s["op"] for s in right], ["SCORE", "SCORE", "SUMMARY"])
            self.assertEqual(float(right[-1]["qcs"]), qcs([3, 3], 1, 5))
            pts = [round(i*2000000/49) + (1000 if i == 150 else 0) for i in range(192)]
            r = sequence(w, 12, 12, 192, image, timestamps=pts, sides="right", simple_step="native", **self.opts)
            self.assertEqual(r[-2]["reason"], "irregular-cadence")
            self.assertEqual(r[-2]["value"], "none")


if __name__ == "__main__":
    unittest.main()
