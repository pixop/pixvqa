"""Score two pairs of packed SDR frames with a local PixVQA worker.

Run python3 examples/fipc_demo.py /path/to/pixvqa. Only the standard
library is required. This synchronous example expects both metrics to
succeed. Interactive clients should also handle timeouts and cancellation.
"""

import argparse
import subprocess


def measure(worker, pairs, width, height, metrics=("psnr", "xpsnr"), sides="both"):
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

    summaries = {}

    def results_until(stop):
        while True:
            op, result = receive()
            if op == stop:
                return result
            name = result["metric"]
            if result["side"] != "pair":
                name += f"[{result['side']}]"
            if op == "SCORE":
                print(f"{name} frame {result['index']} = {result['value']}")
            elif op == "SUMMARY":
                summaries[name] = float(result["value"])
                print(f"{name} pooled = {result['value']}  QCS = {result['qcs']}")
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
        if op != "READY" or ready["minor"] != "5":
            raise RuntimeError("Need FIPC/3.5")

        send("DESCRIBE")
        catalog = {}
        while True:
            op, row = receive()
            if op == "ENDINFO":
                break
            if op == "METRIC":
                catalog[row["name"]] = row["flags"].split(",")
        if not metrics or not set(metrics) <= catalog.keys():
            raise ValueError(f"Choose metrics from {sorted(catalog)}")
        if sides not in ("both", "left", "right"):
            raise ValueError("Choose left, right or both")
        independent = {name for name in metrics if "side" in catalog[name]}
        paired = bool(set(metrics) - independent)
        selected = ("left", "right") if sides == "both" else (sides,)
        requests = {"none", sides, *selected} if independent else {"none"}
        expected = {(name, side) for name in metrics
                    for side in (selected if name in independent else ("pair",))}

        # Use the entire picture on both sides. No file names cross the pipe.
        send(f"BEGIN id=1 mode=buffer count={len(pairs)} metrics={','.join(metrics)} device=cpu threads=1 "
             f"width={width} height={height} format=rgb24 left=left right=right-1 "
             "left-trc=bt709 right-trc=bt709 reference=left timebase=1:1000000 "
             f"fps-num=25 fps-den=1 fps-confidence=exact canvas={width}:{height} "
             f"roi={rect} left-active={rect} right-active={rect} left-nr={rect} right-nr={rect} "
             f"left-color={color} right-color={color} left-levels={levels} right-levels={levels} "
             f"nr-sides={sides if independent else 'none'} qcs=on ranges=none tick-us=1 left-height={height} right-height={height}")
        planned = set()
        while True:
            op, row = receive()
            if op == "ACCEPT" and planned == expected:
                requested = row["next"]
                break
            if op == "PLAN":
                planned.add((row["metric"], row["side"]))
            elif op != "MODEL":
                raise RuntimeError((op, row))

        for index, (reference, test) in enumerate(pairs):
            # Paired metrics always need both frames. For independent
            # metrics the worker can request just one side or neither.
            if requested not in requests:
                raise RuntimeError(f"Unexpected pixel request: {requested}")
            left = paired or requested in ("both", "left")
            right = paired or requested in ("both", "right")
            if (left and len(reference) != size) or (right and len(test) != size):
                raise ValueError("Expected packed RGB24")
            pts = index * 40000  # microseconds at 25 fps
            send(f"FRAME id=1 index={index} pts={pts} duration=40000 "
                 f"left-pts={pts} right-pts={pts} left-key={pts}:0 right-key={pts}:0 "
                 f"left-bytes={size if left else 0} right-bytes={size if right else 0}",
                 reference if left else b"", test if right else b"")
            ack = results_until("ACK")
            requested = ack["next"]
            if int(ack["index"]) != index or (index == len(pairs) - 1 and requested != "none"):
                raise RuntimeError("Unexpected frame acknowledgement")

        # Deferred scores and summaries follow END.
        send(f"END id=1 count={len(pairs)}")
        done = results_until("DONE")
        if done["status"] != "ok" or int(done["count"]) != len(pairs):
            raise RuntimeError(done)
        send("QUIT")
        if process.wait(timeout=5):
            raise RuntimeError("Worker failed on exit")
        return summaries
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
