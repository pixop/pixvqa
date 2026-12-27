"""Exercise the actual native worker without Python ML or video dependencies."""
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("PIXVQA_BIN", ROOT / "build/cpu/pixvqa")).resolve()
FIXTURE = ROOT / "tests/fixtures/fipc3.golden"
QUIT = b"FIPC/3 QUIT\n"


def begin(job=1, mode="frame", count=1, metrics="psnr", device="auto", size=32):
    return (f"FIPC/3 BEGIN id={job} mode={mode} count={count} metrics={metrics} device={device} "
            f"threads=2 width={size} height={size} format=rgb24 left=left right=right-1 "
            "left-trc=sdr right-trc=sdr reference=left timebase=1:1000000 "
            "fps-num=25 fps-den=1 fps-confidence=exact\n").encode()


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
        for row in range(0, w, 2):
            for col in range(0, w, 2):
                start = row * w + col
                delta = sum(rgb[3 * i + channel] - luma[i] for i in (start, start+1, start+w, start+w+1))
                result.append(128 + nearest(112 * delta / (4 * 255 * scale)))
    return result


class WorkerTests(unittest.TestCase):
    def exchange(self, data, valid=True):
        reply = subprocess.run([BIN, "--frame-ipc-worker"], input=data, capture_output=True, timeout=15)
        self.assertEqual(reply.returncode, 0 if valid else 2, reply.stderr + reply.stdout)
        if not valid:
            self.assertIn(b"pixvqa frame worker:", reply.stderr)
        self.assertTrue(reply.stdout.startswith(b"FIPC/3 READY "))
        self.assertNotIn(b"\r", reply.stdout)
        self.assertTrue(reply.stdout.endswith(b"\n"))
        return reply.stdout.decode("ascii").splitlines()

    def test_wire_fixture(self):
        requests = bytearray()
        expected = []
        for entry in FIXTURE.read_text().splitlines():
            if entry.startswith("> "):
                requests.extend((entry[2:] + "\n").encode())
            elif entry.startswith("# "):
                requests.extend(bytes.fromhex(entry[2:]))
            else:
                self.assertTrue(entry.startswith("< "))
                expected.append(entry[2:])
        actual = self.exchange(requests)
        actual[0] = re.sub(r"version=\S+ build=\S+", "version=fixture build=cpu", actual[0])
        self.assertEqual(actual, expected)

    def test_stream_cancel_and_reuse(self):
        pair = bytes(32*32*6)
        for mode, count in (("stream", 2), ("buffer", 2), ("capture", 0)):
            data = (begin(1, mode, count) + header(1, 0, -40000) + pair + header(1, 1, 0) + pair + end(1, 2) +
                    begin(2, mode, 0) + header(2, 0) + pair + b"FIPC/3 CANCEL id=2\n" +
                    begin(3) + header(3, pts="unknown") + pair + end(3) + QUIT)
            lines = self.exchange(data)[1:]
            self.assertEqual([x.split()[1] for x in lines],
                             "ACCEPT SCORE ACK SCORE ACK DONE ACCEPT SCORE ACK DONE ACCEPT SCORE ACK DONE".split())
            self.assertEqual(lines[3], "FIPC/3 SCORE id=1 index=1 metric=psnr value=inf")
            self.assertEqual(lines[5], "FIPC/3 DONE id=1 count=2 span-us=80000 status=ok")
            self.assertEqual(lines[9], "FIPC/3 DONE id=2 count=1 span-us=40000 status=cancelled")
            self.assertEqual(lines[-1], "FIPC/3 DONE id=3 count=1 span-us=unknown status=ok")

    def test_unsupported_jobs_do_not_read_pixels(self):
        for request, reason in [
            (begin(metrics="cvqa-hdr-nr,simplevqa,vmaf"), "unsupported-metric"),
            (begin(size=31), "requires-even-dimensions"),
            (begin(metrics="ssim,msssim", size=20), "requires-22x22"),
            (begin().replace(b"left-trc=sdr", b"left-trc=hlg"), "requires-sdr-rgb24"),
            (begin().replace(b"right-trc=sdr", b"right-trc=pq"), "requires-sdr-rgb24"),
            (begin().replace(b"rgb24", b"rgb48"), "requires-sdr-rgb24"),
            *((begin(device=d), "unsupported-device") for d in ("gpu", "cuda", "mps")),
        ]:
            with self.subTest(request=request):
                lines = self.exchange(request + begin(2) + b"FIPC/3 CANCEL id=2\n" + QUIT)[1:]
                self.assertIn("reason=" + reason, lines[0])
                self.assertEqual(lines[-3], "FIPC/3 DONE id=1 count=0 span-us=0 status=unavailable")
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
