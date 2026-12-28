"""Score two pairs of packed SDR frames with a local PixVQA worker.

Run python3 examples/fipc_demo.py /path/to/pixvqa. Only the standard
library is required. This synchronous example expects both metrics to
succeed. Interactive clients should also handle timeouts and cancellation.
"""

import argparse
import subprocess


def measure(worker, pairs, width, height):
    """Send a buffer of aligned (reference, test) RGB24 byte strings at 25 fps."""
    def send(record, *images):
        process.stdin.write(f"FIPC/3 {record}\n".encode("ascii"))
        for image in images:
            process.stdin.write(image)
        process.stdin.flush()

    def receive():
        line = process.stdout.readline(4098)
        if not line.startswith(b"FIPC/3 ") or not line.endswith(b"\n"):
            raise RuntimeError(f"Missing or invalid worker response: {line!r}")
        _, op, *fields = line.decode("ascii").split()
        if op in ("SKIP", "ERROR"):
            raise RuntimeError(line.decode("ascii").strip())
        return op, dict(item.split("=", 1) for item in fields)

    def results_until(stop):
        while True:
            op, result = receive()
            if op == stop:
                return result
            if op == "SCORE":
                print(f"{result['metric']} frame {result['index']} = {result['value']}")
            elif op == "SUMMARY":
                print(f"{result['metric']} pooled = {result['value']}  QCS = {result['qcs']}")
            else:
                raise RuntimeError((op, result))

    size = width * height * 3
    rect = f"0:0:{width}:{height}"
    color = "bt709:rgb:full:8:full:8"
    levels = "1:100:1000:1.2"
    process = subprocess.Popen([worker, "--frame-ipc-worker"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        op, ready = receive()
        if (op != "READY" or int(ready["minor"]) != 4
                or not {"psnr", "xpsnr"} <= set(ready["metrics"].split(","))):
            raise RuntimeError("Need FIPC/3.4 with PSNR and XPSNR")

        # Use the entire picture on both sides. No file names cross the pipe.
        send(f"BEGIN id=1 mode=buffer count={len(pairs)} metrics=psnr,xpsnr device=cpu threads=1 "
             f"width={width} height={height} format=rgb24 left=left right=right-1 "
             "left-trc=bt709 right-trc=bt709 reference=left timebase=1:1000000 "
             f"fps-num=25 fps-den=1 fps-confidence=exact canvas={width}:{height} "
             f"roi={rect} left-active={rect} right-active={rect} left-nr={rect} right-nr={rect} "
             f"left-color={color} right-color={color} left-levels={levels} right-levels={levels} "
             "nr-sides=none deferred=on qcs=on ranges=none tick-us=1 cvqa-interval=1")
        op, plan = receive()
        if op != "ACCEPT" or plan["metrics"] != "psnr,xpsnr":
            raise RuntimeError((op, plan))

        for index, (reference, test) in enumerate(pairs):
            if len(reference) != size or len(test) != size:
                raise ValueError("Expected packed RGB24 on both sides")
            pts = index * 40000  # microseconds at 25 fps
            send(f"FRAME id=1 index={index} pts={pts} duration=40000 "
                 f"left-pts={pts} right-pts={pts} left-key={pts}:0 right-key={pts}:0 "
                 f"left-bytes={size} right-bytes={size}", reference, test)
            if int(results_until("ACK")["index"]) != index:
                raise RuntimeError("Unexpected frame acknowledgement")

        # PSNR arrived before each ACK. XPSNR and both summaries follow END.
        send(f"END id=1 count={len(pairs)}")
        done = results_until("DONE")
        if done["status"] != "ok" or int(done["count"]) != len(pairs):
            raise RuntimeError(done)
        send("QUIT")
        if process.wait(timeout=5):
            raise RuntimeError("Worker failed on exit")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", help="path to the pixvqa executable")
    gray = bytes([128]) * (64 * 64 * 3)
    lighter = bytes([136]) * len(gray)
    measure(parser.parse_args().worker, [(gray, gray), (gray, lighter)], 64, 64)
