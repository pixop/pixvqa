"""Protocol driver for the sequence tests and optional CVQA qualification."""
from __future__ import annotations

import math

from frame_cvqa import METRIC, crop, request
from test_frame_ipc import end


def begin_sequence(job, width, height, count, *, mode="buffer", fps=(30, 1),
                   tick=1, interval=1, qcs="on", ranges="none", transfers=("hlg", "pq"),
                   metrics=METRIC, simple_step=None, mos_heights=None, vmaf_distance=None, cvvdp_display=None, **options):
    selected = set(metrics.split(","))
    if not selected.intersection({METRIC, "cambi", "simplevqa", "hdr-chipqa"}):
        options["sides"] = "none"
    data = request(job, width, height, transfers, metrics=metrics, **options).decode().strip()
    data = data.replace("mode=frame count=1", f"mode={mode} count={count}")
    confidence = "estimated" if fps[0] else "unknown"
    data = data.replace("fps-num=0 fps-den=1 fps-confidence=unknown",
                        f"fps-num={fps[0]} fps-den={fps[1]} fps-confidence={confidence}")
    if selected.intersection({"vmaf", "xpsnr", "simplevqa", "cvvdp", "hdr-chipqa"}):
        data += " deferred=on"
    if cvvdp_display is not None:
        data += f" cvvdp-display={cvvdp_display}"
    if vmaf_distance is not None:
        data += f" vmaf-distance={vmaf_distance}"
    if mos_heights is not None:
        data += f" mos-left-height={mos_heights[0]} mos-right-height={mos_heights[1]}"
    if simple_step is not None:
        data += f" simple-step={simple_step}"
    return f"{data} qcs={qcs} ranges={ranges} tick-us={tick} cvqa-interval={interval}\n".encode()


def sequence(worker, width, height, frames, source, *, mode="buffer", fps=(30, 1),
             interval=1, timestamps=None, origin=0, cancel=None, **options):
    """Supply packed RGB on demand, exercising the same sequence in both modes."""
    count = frames if mode == "buffer" else 0
    worker.job += 1
    worker.write(begin_sequence(worker.job, width, height, count, mode=mode, fps=fps, interval=interval, **options))
    records = []
    while True:
        reply = worker.read()
        records.append(reply)
        if reply["op"] == "DONE":
            return records
        if reply["op"] == "ACCEPT":
            break
    accepted = reply["metrics"].split(",")
    native = any(m not in (METRIC, "cambi", "simplevqa", "hdr-chipqa") for m in accepted)
    dense = [reply.get(key) for key in ("simple-sides", "chip-sides", "cambi-sides")]
    step = int(reply["cvqa-step"])
    if METRIC in accepted:
        assert step == max(1, math.floor(round(fps[0] / fps[1]) * interval + .5)), reply
    else:
        assert step == 0
    size = 3 if options.get("depth") == 8 else 6
    roi = options.get("roi", f"0:0:{width}:{height}") if native else "0:0:0:0"
    duration = round(1000000 * fps[1] / fps[0]) if fps[0] else 40000
    for i in range(frames):
        if i == cancel:
            worker.write(f"FIPC/3 CANCEL id={worker.job}\n".encode())
            records.append(worker.read("DONE"))
            return records
        take = step and i % step == step // 2 and (not count or i // step < count // step)
        payload = []
        for side in ("left", "right"):
            rect = reply[side + "-region"] if take or "both" in dense or side in dense else roi
            image = source(i, side) if rect != "0:0:0:0" else b""
            payload.append(crop(image, width, size, rect))
        pts = timestamps[i] if timestamps else origin + round(i * 1000000 * fps[1] / (fps[0] or 25))
        worker.write((f"FIPC/3 FRAME id={worker.job} index={i} pts={pts} duration={duration} "
                      f"left-pts={pts} right-pts={pts} left-key={pts}:2 right-key={pts}:5 "
                      f"left-bytes={len(payload[0])} right-bytes={len(payload[1])}\n").encode())
        for data in payload:
            if data:
                worker.write(data)
        while True:
            item = worker.read()
            records.append(item)
            if item["op"] == "ACK":
                assert int(item["index"]) == i
                break
            assert item["op"] in ("SCORE", "ERROR"), item
            expected = i + 1 - step + step//2 if item["metric"] == METRIC else i
            assert int(item["index"]) == expected, item
            if item["metric"] == METRIC:
                assert (i+1) % step == 0 and item.get("kind", "sample") == "sample"
    worker.write(end(worker.job, frames))
    for metric in accepted:
        if metric in ("vmaf", "xpsnr", "cvvdp"):
            for i in range(frames):
                item = worker.read()
                assert item["op"] in ("SCORE", "ERROR") and item["metric"] == metric and int(item["index"]) == i, item
                records.append(item)
    while True:
        item = worker.read()
        records.append(item)
        if item["op"] == "DONE":
            return records
        if item["op"] in ("SCORE", "ERROR"):
            assert item["metric"] == "simplevqa" and options.get("simple_step") is not None, item
        else:
            assert item["op"] in ("SUMMARY", "POOLED"), item


def qcs(scores, lower, upper):
    """Independent survival integral on the step distribution, including ties."""
    points = [s for s in scores if not math.isnan(s)]
    knots = sorted({lower, upper, *(s for s in points if lower < s < upper)})
    area = math.fsum((b-a) * sum(v >= b for v in points) for a, b in zip(knots, knots[1:]))
    return 100 * area / (upper-lower) / len(points)
