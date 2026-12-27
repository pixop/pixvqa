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
from frame_sequence import begin_sequence, sequence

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
    elif op == b"FINISH":
        side, count = fields
        frames = data.pop(side)
        assert len(frames) == int(count)
        print(f"FIPC/3 VALUE value={sum(frames[::step])} " + mem, flush=True)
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
                for op in ("LOADED", "LOADED", "ACCEPT"):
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

    def test_scheduling_and_cancel(self):
        with Worker(self.config) as w:
            self.assertNotIn("simplevqa", w.ready["qcs"])
            r = sequence(w, 12, 12, 191, image, **self.opts)
            self.assertEqual(r[-1]["status"], "unavailable")
            self.assertEqual([s["reason"] for s in r[:-1]], ["need-eight-spatial-samples"]*2)
            self.assertFalse((self.root/"simple-loads").exists())
            r = sequence(w, 12, 12, 191, image, mode="capture", **self.opts)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertEqual([s["reason"] for s in r[-3:-1]], ["need-eight-spatial-samples"]*2)
            r = sequence(w, 12, 12, 192, image, mode="capture", cancel=105, **self.opts)
            self.assertEqual(r[-1]["status"], "cancelled")
            self.assertFalse(any(s["op"] == "POOLED" for s in r))
            for mode in ("buffer", "capture"):
                for n in (8, 9):
                    r = sequence(w, 12, 12, n*24, image, mode=mode, **self.opts)
                    self.assertEqual(r[0]["warm"], "yes")
                    self.assertEqual(r[-1]["status"], "ok")
                    self.assertFalse(any(s["op"] in ("SUMMARY", "SCORE") for s in r))
                    for s, base in zip(r[-3:-1], (1, 4)):
                        self.assertEqual(s["op"], "POOLED")
                        self.assertEqual(int(s["samples"]), n)
                        self.assertNotIn("qcs", s)
                        self.assertEqual(float(s["value"]), sum(range(base, n*24, 24)))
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
            self.assertEqual(float(r[-2]["value"]), sum(range(14, 46, 4)))
            r = sequence(w, 12, 12, 32, image, transfers=("bt709", "bt709"), sides="right",
                         roi="2:2:6:6", ranges="psnr:20:65", **args)
            self.assertEqual(r[-1]["status"], "ok")
            self.assertEqual([(s["metric"], s["side"]) for s in r if s["op"] == "SUMMARY"],
                             [("psnr", "pair"), ("cvqa-hdr-nr", "right")])
            self.assertEqual(r[-2]["side"], "right")
            self.assertEqual(float(r[-2]["value"]), sum(range(30, 62, 4)))

    def test_partial_failure_and_bad_clock(self):
        with Worker(self.config, FAIL_LEFT="yes") as w:
            r = sequence(w, 12, 12, 192, image, **self.opts)
            self.assertEqual(r[-1]["status"], "partial")
            self.assertEqual(r[-3]["reason"], "out-of-memory")
            self.assertEqual(r[-2]["reason"], "none")
            pts = [round(i*2000000/49) + (1000 if i == 150 else 0) for i in range(192)]
            r = sequence(w, 12, 12, 192, image, timestamps=pts, sides="right", **self.opts)
            self.assertEqual(r[-2]["reason"], "irregular-cadence")
            self.assertEqual(r[-2]["value"], "none")


if __name__ == "__main__":
    unittest.main()
