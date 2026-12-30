"""Protocol driver for the sequence tests and optional CVQA qualification."""
from __future__ import annotations

import math

from frame_cvqa import METRIC, crop, regions, request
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
    left, right = mos_heights or (height, height)
    data += f" left-height={left} right-height={right}"
    if cvvdp_display is not None:
        data += f" opt-cvvdp-display={cvvdp_display}"
    if vmaf_distance is not None:
        data += f" opt-vmaf-distance={vmaf_distance}"
    if simple_step is not None:
        data += f" opt-simplevqa-step={simple_step}"
    if METRIC in selected:
        data += f" opt-cvqa-interval={interval}"
    return f"{data} qcs={qcs} ranges={ranges} tick-us={tick}\n".encode()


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
    plans = {(r["metric"], r["side"]): r for r in records if r["op"] == "PLAN"}
    assert plans
    for (name, _), plan in plans.items():
        if name == METRIC:
            step = max(1, math.floor(round(fps[0] / fps[1]) * interval + .5))
            assert int(plan["step"]) == step and int(plan["offset"]) == step//2, plan
    requested = reply["next"]
    size = 3 if options.get("depth") == 8 else 6
    duration = round(1000000 * fps[1] / fps[0]) if fps[0] else 40000
    for i in range(frames):
        if i == cancel:
            worker.write(f"FIPC/3 CANCEL id={worker.job}\n".encode())
            records.append(worker.read("DONE"))
            return records
        payload = []
        crops = regions(plans.values(), width, height, options, requested)
        for side, rect in zip(("left", "right"), crops):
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
                requested = item["next"]
                break
            assert item["op"] in ("SCORE", "ERROR"), item
            plan = plans[item["metric"], item["side"]]
            step = int(plan["step"])
            assert worker.metrics[item["metric"]]["delivery"] == "live"
            assert (i+1) % step == 0 and int(item["index"]) == i+1-step+int(plan["offset"]), item
    if count:
        assert requested == "none"
    worker.write(end(worker.job, frames))
    pending = set(plans)
    while True:
        item = worker.read()
        records.append(item)
        if item["op"] == "DONE":
            assert not pending
            return records
        key = item["metric"], item["side"]
        assert key in pending
        if item["op"] in ("SCORE", "ERROR"):
            assert worker.metrics[item["metric"]]["delivery"] == "deferred", item
        else:
            assert item["op"] == "SUMMARY", item
            pending.remove(key)
            trace = [r for r in records if r["op"] in ("SCORE", "ERROR") and (r["metric"], r["side"]) == key]
            plan = plans[key]
            step, offset = int(plan["step"]), int(plan["offset"])
            n = 0 if worker.metrics[key[0]]["delivery"] == "pooled" else frames//step
            assert [int(r["index"]) for r in trace] == [i*step+offset for i in range(n)]
            assert int(item["samples"]) == sum(r["op"] == "SCORE" for r in trace)
            assert int(item["excluded"]) == n-int(item["samples"])


def qcs(scores, lower, upper):
    """Independent survival integral on the step distribution, including ties."""
    points = [s for s in scores if not math.isnan(s)]
    knots = sorted({lower, upper, *(s for s in points if lower < s < upper)})
    area = math.fsum((b-a) * sum(v >= b for v in points) for a, b in zip(knots, knots[1:]))
    return 100 * area / (upper-lower) / len(points)
