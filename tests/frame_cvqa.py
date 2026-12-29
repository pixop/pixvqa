"""Small independent FIPC/3 driver for mock tests and real-model qualification."""
import os
from pathlib import Path
import subprocess

from test_frame_ipc import BIN, ROOT, QUIT, end, header

METRIC = "cvqa-hdr-nr"


def reference_device(device):
    """Only frame adapters support MPS. Compare those predictions against CPU."""
    return "cpu" if device == "mps" else device


def check_device(model, requested):
    if requested == "auto":
        assert model["device"] in ("cpu", "cuda"), model
    else:
        assert model["device"] == requested and model["fallback"] == "none", model


def crop(data, width, step, rect):
    x, y, w, h = map(int, rect.split(":"))
    if (x, y, w, h) == (0, 0, width, len(data) // (width * step)):
        return data
    return b"".join(data[(r * width + x)*step:(r * width + x + w)*step] for r in range(y, y+h))


def request(job, width, height, transfers, *, device="cpu", sides="both", metrics=METRIC,
            levels=("1:100:1000:1.2", "1:100:1000:1.2"), rects=None, roi=None, depth=16, threads=4):
    full = f"0:0:{width}:{height}"
    roi = roi or full
    lnr, rnr = rects or (full, full)
    left, right = transfers
    w, h = roi.split(":")[2:]
    fmt = "rgb24" if depth == 8 else "rgb48le"

    def color(trc):
        prim = "bt2020" if trc in ("pq", "hlg") else "bt709"
        return f"{prim}:rgb:full:{depth}:full:{depth}"

    return (f"FIPC/3 BEGIN id={job} mode=frame count=1 metrics={metrics} device={device} threads={threads} "
            f"width={w} height={h} format={fmt} left=left right=right-2 left-trc={left} right-trc={right} "
            f"reference=left timebase=1:1000000 fps-num=0 fps-den=1 fps-confidence=unknown "
            f"canvas={width}:{height} roi={roi} left-active={full} right-active={full} left-nr={lnr} right-nr={rnr} "
            f"left-color={color(left)} right-color={color(right)} left-levels={levels[0]} right-levels={levels[1]} "
            f"nr-sides={sides}\n").encode()


def regions(records, width, height, options, requested):
    """Only send pixels covered by a paired plan or a requested independent side."""
    full = f"0:0:{width}:{height}"
    plans = {r["side"] for r in records if r["op"] == "PLAN"}
    assert requested in ("none", "left", "right", "both")
    roi = options.get("roi") or full
    for side, region in zip(("left", "right"), options.get("rects") or (full, full)):
        areas = [roi] if "pair" in plans else []
        if requested in (side, "both"):
            assert side in plans
            areas.append(region)
        if not areas:
            yield "0:0:0:0"
            continue
        boxes = [list(map(int, area.split(":"))) for area in areas]
        x, y = min(a[0] for a in boxes), min(a[1] for a in boxes)
        w, h = max(a[0]+a[2] for a in boxes)-x, max(a[1]+a[3] for a in boxes)-y
        assert w > 0 and h > 0 and x+w <= width and y+h <= height
        yield f"{x}:{y}:{w}:{h}"


class Worker:
    def __init__(self, config, *, binary=BIN, **options):
        self.p = subprocess.Popen([binary, "--frame-ipc-worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env={**os.environ, "PIXVQA_LEARNED_CONFIG": str(config),
                                       "PIXVQA_CVQAHDR_PYTHON": "", "PIXVQA_SIMPLEVQA_PYTHON": "",
                                       "PIXVQA_CVVDP_PYTHON": "", "PIXVQA_HDR_CHIPQA_FEATURE_PYTHON": "",
                                       "PIXVQA_HDR_CHIPQA_INFERENCE_PYTHON": "", **options})
        self.job = 0

    def __enter__(self):
        self.ready = self.read("READY")
        assert self.ready["minor"] == "5"
        self.metrics, self.options, self.presets = {}, {}, {}
        self.write(b"FIPC/3 DESCRIBE\n")
        while True:
            row = self.read()
            if row["op"] == "ENDINFO":
                break
            collection = {"METRIC": self.metrics, "OPTION": self.options, "PRESET": self.presets}[row["op"]]
            assert row["name"] not in collection
            collection[row["name"]] = row
        self.available = {name for name, row in self.metrics.items() if "unavailable" not in row["flags"].split(",")}
        self.qcs = {name for name, row in self.metrics.items() if row["lower"] != "none"}
        return self

    def __exit__(self, typ, *_):
        try:
            if typ:
                self.p.kill()
            else:
                self.write(QUIT)
            code = self.p.wait(timeout=5)
            if not typ:
                assert code == 0, code
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            self.p.stdin.close()
            self.p.stdout.close()

    def write(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def read(self, expected=None):
        line = self.p.stdout.readline(4098)
        assert line.startswith(b"FIPC/3 ") and line.endswith(b"\n"), line
        _, op, *fields = line.decode("ascii").split()
        assert expected is None or op == expected, line
        record = dict(op=op, **dict(kv.split("=") for kv in fields))
        if "id" in record:
            assert int(record["id"]) == self.job, line
        return record

    def preload(self, device="cpu", threads=4):
        self.write(f"FIPC/3 PRELOAD id=0 metric={METRIC} device={device} threads={threads} nr-sides=both\n".encode())
        return self.read()

    def frame(self, width, height, left, right, transfers=("hlg", "pq"), **options):
        self.job += 1
        self.write(request(self.job, width, height, transfers, **options))
        replies = []
        while True:
            reply = self.read()
            replies.append(reply)
            if reply["op"] == "DONE":
                break
            if reply["op"] == "ACCEPT":
                step = 3 if options.get("depth") == 8 else 6
                lrect, rrect = regions(replies, width, height, options, reply["next"])
                a = crop(left, width, step, lrect)
                b = crop(right, width, step, rrect)
                control = header(job=self.job, size=1)
                self.write(control.replace(b"left-bytes=3", f"left-bytes={len(a)}".encode())
                           .replace(b"right-bytes=3", f"right-bytes={len(b)}".encode()))
                self.write(a)
                self.write(b)
            if reply["op"] == "ACK":
                self.write(end(self.job))
        return replies


def mock_config(directory):
    """Test the true native worker without ML dependencies. Save its RGB8 inputs."""
    root = Path(directory)
    adapter = root / "pixvqa_cvqahdr"
    adapter.mkdir()
    (root / "NR").mkdir()
    (root / "NR" / "NR_model.py").touch()
    for ext in ("npy", "pth"):
        (root / ("NR_HDR_VQA." + ext)).touch()
    (adapter / "frame_ipc.py").write_text(MOCK, encoding="utf-8")
    config = root / "learned.toml"
    import sys
    config.write_text(f"""[learned]
adapter_path = "./"
[cvqa-hdr-nr]
repository = "./"
python = '{sys.executable}'
""", encoding="utf-8")
    return config


MOCK = r'''
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(newline="\n")
root = Path(__file__).parent.parent
mode = os.environ.get("TEST_BACKEND")
with (root / "loads").open("a") as loads:
    print(os.getpid(), file=loads)
if mode == "fail":
    print("FIPC/3 ERROR reason=checkpoint-mismatch", flush=True)
    sys.exit(1)
mem = "rss=4096 allocated=0 reserved=0"
requested = sys.argv[sys.argv.index("--device") + 1]
backend = "cpu fallback=no-accelerator auto-reuse=yes"
if mode == "auto-cuda":
    backend = "cpu fallback=none auto-reuse=no" if requested == "cpu" else "cuda fallback=none auto-reuse=yes"
if mode == "accelerators" and requested in ("mps", "cuda", "gpu"):
    backend = ("mps" if requested == "mps" else "cuda") + " fallback=none"
elif mode == "wrong-mps":
    backend = "mps fallback=none"
elif mode == "mps-fallback":
    backend = "mps fallback=no-accelerator"
print("FIPC/3 LOADED device=" + backend + " revision=" + "a"*40 +
      " checkpoint=" + "b"*64 + " profile=" + "c"*64 + " " + mem, flush=True)
source = sys.stdin.buffer
for i in range(1000):
    line = source.readline()
    if not line:
        break
    if line.startswith(b"POOL "):
        import struct
        with (root / "pools").open("ab") as out:
            out.write(line)
        count = int(line.split()[1])
        values = struct.unpack(f"={count}f", source.read(count*4))
        raw = sum(values)/count + (1 if mode == "bad-pool" else 0)
        score = 10*raw*raw if mode == "sequence" else 7.5
        mos = ""
        if len(line.split()) == 4 and mode != "missing-mos":
            _, _, transfer, h = line.split()
            height = int(h)
            method = ("anchor" if height in (1080, 2160) else
                      "interpolated" if 1080 < height < 2160 else "extrapolated")
            assert transfer in (b"sdr", b"pq")
            estimate = 6.0 if mode == "bad-mos" else 3.25 if transfer == b"pq" else 2.75
            mos = f" estimated-mos={estimate} mos-method={method} mos-version=fixture"
        print(f"FIPC/3 VALUE raw={raw} value={score} " + mem + mos, flush=True)
        continue
    _, w, h = line.split()
    data = source.read(int(w)*int(h)*3)
    (root / f"{i}.rgb").write_bytes(data)
    if mode == "crash":
        sys.exit(1)
    if mode == "oom" and i == 0:
        print("FIPC/3 ERROR reason=out-of-memory", flush=True)
    elif mode == "sequence":
        raw = data[0]/255
        print(f"FIPC/3 VALUE raw={raw} value={10*raw*raw} " + mem, flush=True)
    elif mode == "nan":
        print("FIPC/3 VALUE raw=nan value=7.5 " + mem, flush=True)
    else:
        print(f"FIPC/3 VALUE raw={data[0]/255} value=7.5 " + mem, flush=True)
'''
