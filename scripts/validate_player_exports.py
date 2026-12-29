#!/usr/bin/env python3
"""Compare video-compare reports with the original PixVQA worker replies."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def relay():
    """Pass the original binary input pipe through, recording only replies."""
    path = os.environ["PIXVQA_REPLY_LOG"]
    worker = os.environ["PIXVQA_REAL_BIN"]
    # Flush before forwarding. A player may end the helper immediately
    # after DONE, without waiting for Python's buffered file teardown.
    with open(path, "xb") as replies:
        with subprocess.Popen([worker, "--frame-ipc-worker"], stdin=sys.stdin.buffer,
                              stdout=subprocess.PIPE) as proc:
            try:
                for line in proc.stdout:
                    replies.write(line)
                    replies.flush()
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                return proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def read_replies(lines):
    ready = {}
    jobs = defaultdict(list)
    for line in lines:
        proto, op, *fields = line.split()
        check(proto, "FIPC/3", "reply protocol")
        record = dict(field.split("=", 1) for field in fields)
        if op == "READY":
            ready = record
        elif "id" in record:
            jobs[int(record["id"])].append((op, record))
    return ready, jobs


def read_report(path):
    if path.suffix == ".json":
        report = json.loads(path.read_text(encoding="utf-8"))
        check(report["schema_version"], 2, "JSON schema")
        return report
    check(path.suffix, ".csv", "file type")
    out = {"worker": {}, "job": {}, "models": {}, "inputs": {}, "sampling": {},
           "timeline": [], "samples": [], "summaries": []}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            check(row["schema_version"], "2", "CSV schema")
            kind = row["record"]
            if kind in ("pair", "sample", "summary"):
                table = {"pair": "timeline", "sample": "samples", "summary": "summaries"}[kind]
                out[table].append({k: v or None for k, v in row.items()})
            elif kind in ("job", "worker", "input", "model", "sampling"):
                if kind == "input":
                    fields = out["inputs"].setdefault(row["side"], {})
                elif kind == "sampling":
                    fields = out["sampling"].setdefault(row["metric"], {})
                elif kind == "model":
                    fields = out["models"].setdefault(row["metric"], {})
                else:
                    fields = out[kind]
                fields[row["field"]] = row["data"] or None
    return out


def number(value):
    return None if value in ("none", "unknown", None) else float(value)


def score(row, record):
    value = record.get("value", "none")
    status = {"inf": "positive-infinity", "none": "unavailable"}.get(value, "ok")
    check(row["status"], status, "score status")
    check(number(row["value"]), None if value == "inf" else number(value), "score")
    check(number(row["raw"]), number(record.get("raw")), "raw prediction")
    reason = record.get("reason", "none")
    check(row["reason"], None if reason == "none" else reason, "reason")


def validate_mos(row, record, report):
    """Match the wire reply and re-evaluate the *pooled* CVQA score."""
    for key in ("estimated_mos", "mos_height", "mos_method", "mos_version", "mos_reason"):
        actual = row.get(key)
        expected = record.get(key.replace("_", "-"))
        if expected == "none":
            expected = None
        if key in ("estimated_mos", "mos_height"):
            actual, expected = number(actual), number(expected)
        check(actual, expected, key)
    if "mos-height" not in record:
        return
    check(row["metric"], "cvqa-hdr-nr", "MOS metric")
    source = report["inputs"][row["side"]]
    height = int(source["height"])
    check(int(row["mos_height"]), height, "MOS source height")
    if row["status"] != "ok" or row["mos_reason"]:
        check(row["estimated_mos"], None, "unavailable MOS")
        return
    # The transfer refers to the rendered pixels, including HLG rendered to PQ.
    transfer = "pq" if source["transfer"] in ("hlg", "pq") else "sdr"
    from pixvqa_cvqahdr.mos_calibration import predict_sequence_mos
    result = predict_sequence_mos(float(row["value"]), transfer=transfer, encoded_height=height)
    check(float(row["estimated_mos"]), result.estimate, "MOS from pooled CVQA")
    check(row["mos_method"], result.method, "MOS resolution method")
    check(row["mos_version"], result.version, "MOS calibration version")


def validate(report, ready, jobs):
    job = report["job"]
    replies = jobs[int(job["job_id"])]
    worker = report["worker"]
    check(ready["minor"], "5", "worker minor")
    check(worker["protocol"], "FIPC/3.5", "worker protocol")
    for key in ("version", "build"):
        check(worker[key], ready[key], key)
    if not replies or replies[-1][0] != "DONE":
        raise ValueError("no terminal DONE for this job")
    done = replies[-1][1]
    count = int(done["count"])
    check(int(job["processed_pairs"]), count, "processed pairs")
    check([int(r["index"]) for op, r in replies if op == "ACK"], list(range(count)), "ACKs")
    if count:
        check(number(job["span_us"]), number(done["span-us"]), "span")
        check(len(report["timeline"]), count, "pair count")
    if done["status"] == "ok":
        short = job["coverage"] == "partial-eof" or any(
            row["qcs_status"] == "unavailable" and
            not (row["metric"] == "simplevqa" and row["qcs_reason"] == "need-two-samples" and int(row["samples"]) == 1)
            for row in report["summaries"])
        check(job["status"], "partial" if short else "complete", "status")
    elif done["status"] not in ("partial", "unavailable") or job["status"] not in ("partial", "unavailable"):
        raise ValueError(f"unexpected DONE/report status: {done['status']}/{job['status']}")

    # Match by sample identity, never reply order. VMAF may flush at END.
    def key(row):
        return row["metric"], row.get("side", "pair")

    summaries = {key(r): r for r in report["summaries"]}
    samples = {(key(r), int(r["index"])): r for r in report["samples"]}
    check(len(summaries), len(report["summaries"]), "unique summaries")
    check(len(samples), len(report["samples"]), "unique samples")
    traces = defaultdict(list)
    qcs_count = 0
    plans = {}
    for op, r in replies:
        if op == "MODEL":
            model = report["models"][r["metric"]]
            for field, value in r.items():
                if field in ("metric", "id", "rss", "allocated", "reserved"):
                    continue
                tag, sep, name = field.partition("-")
                name = name.replace("-", "_") if sep else field
                if tag in ("bool", "warm"):
                    check(str(model[name]).lower(), "true" if value == "yes" else "false", field)
                elif tag == "real":
                    check(float(model[name]), float(value), field)
                else:
                    check(str(model[name]), value, field)
        elif op == "PLAN":
            plans[key(r)] = r
            row = summaries[key(r)]
            check(row["effective_transfer"], r["effective"], "effective transfer")
            check(row["input"], r["input"], "metric input")
            check(str(row["experimental"]).lower(), "true" if r["experimental"] == "yes" else "false", "experimental")
            if job["mode"] != "frame":
                schedule = report["sampling"][r["metric"]]
                check(schedule["strategy"], r["sampling"], "sampling strategy")
                for name in ("step", "minimum", "offset", "window"):
                    check(int(schedule[name] or 0), int(r[name]), name)
                check((int(schedule["intervals"]), int(schedule["tail_frames"])), divmod(count, int(r["step"])), "intervals")
        elif op in ("SCORE", "ERROR"):
            index = int(r["index"])
            row = samples.pop((key(r), index))
            score(row, r)
            pair = report["timeline"][index]
            for field in ("index", "pts_us", "left_pts_us", "right_pts_us", "left_key", "right_key"):
                check(row[field], pair[field], field)
            check(row["effective_transfer"], plans[key(r)]["effective"], "sample transfer")
            if op == "SCORE":
                value = math.inf if row["status"] == "positive-infinity" else float(row["value"])
                traces[key(r)].append((index, value))
            if job["mode"] == "frame":
                summary = summaries.pop(key(r))
                score(summary, r)
                validate_mos(summary, r, report)
                check((summary["qcs"], summary["minimum"]), (None, None), "frame-only fields")
        elif op in ("SUMMARY", "SKIP"):
            row = summaries.pop(key(r))
            score(row, r)
            validate_mos(row, r, report)
            if op == "SKIP":
                continue
            if row["kind"] == "pooled-only":
                check((int(r["samples"]), int(r["excluded"])), (0, 0), "pooled trace counts")
                check((row["qcs"], row["minimum"]), (None, None), "pooled-only fields")
                check(r["qcs-reason"], "not-applicable", "pooled QCS")
                continue
            trace = traces[key(r)]
            if r["metric"] == "simplevqa":
                check(row["kind"], "window", "SimpleVQA kind")
                check(row["pooling"], "mean-fp32", "SimpleVQA pooling")
                schedule = report["sampling"][r["metric"]]
                check(int(schedule["window"]), 32, "SimpleVQA motion window")
                sampling = schedule["strategy"]
                if sampling not in ("fixed", "native"):
                    raise ValueError(f"unknown SimpleVQA schedule {sampling}")
                step = 32 if sampling == "fixed" else round(int(job["fps_num"])/int(job["fps_den"]))
                check(int(schedule["step"]), step, "SimpleVQA step")
                check(int(row["samples"])+int(row["excluded"]), count//step, "SimpleVQA intervals")
                if trace:
                    check([i for i, _ in trace], list(range(0, count//step*step, step)), "window starts")
                    mean = math.fsum(v for _, v in trace)/len(trace)
                    if not math.isclose(mean, float(row["value"]), abs_tol=2e-6):
                        raise ValueError("inconsistent SimpleVQA mean")
            check(int(row["samples"]), len(trace), "trace length")
            for field in ("samples", "excluded", "minimum", "worst-index", "qcs", "lower", "upper"):
                name = "qcs_" + field if field in ("upper", "lower") else field.replace("-", "_")
                value = None if r[field] == "inf" else number(r[field])
                check(number(row[name]), value, field)
            if trace:
                index, minimum = min(trace, key=lambda x: x[1])
                if r["metric"] == "cambi":
                    index = max(trace, key=lambda x: x[1])[0]
                    check(r["qcs-reason"], "not-applicable", "CAMBI QCS")
                    mean = math.fsum(v for _, v in trace)/len(trace)
                    if not math.isclose(mean, float(row["value"]), abs_tol=1e-10):
                        raise ValueError("inconsistent CAMBI mean")
                check(row["minimum_status"], "positive-infinity" if math.isinf(minimum) else "ok", "minimum status")
                check(index, int(row["worst_index"]), "worst index")
                check(minimum, number(r["minimum"]), "minimum value")
                check(row["worst_pts_us"], report["timeline"][index]["pts_us"], "worst PTS")
            why = r["qcs-reason"]
            expected_status = {"disabled": "disabled", "none": "ok", "not-applicable": "not-applicable"}.get(why, "unavailable")
            check(row["qcs_status"], expected_status, "QCS status")
            if expected_status == "unavailable":
                check(row["qcs_reason"], why, "QCS reason")
            if r["qcs"] != "none":
                lower, upper = float(row["qcs_lower"]), float(row["qcs_upper"])
                area = math.fsum(max(0, min(x, upper) - lower) for _, x in trace)
                expected = 100 * area / (upper - lower) / len(trace)
                if not math.isclose(float(row["qcs"]), expected, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{key(r)} QCS from exported samples: expected {expected}")
                qcs_count += 1
    check(len(samples), 0, "unmatched samples")
    check(len(summaries), 0, "unmatched summaries")
    return qcs_count


def validate_cvqa(report, profile):
    """Independently apply the checked four-parameter profile to exported raw values."""
    model = report["models"].get("cvqa-hdr-nr")
    if not model:
        return
    import numpy as np
    import torch

    check(hashlib.sha256(profile.read_bytes()).hexdigest(), model["profile_sha256"], "CVQA profile")
    high, low, center, width = map(float, np.load(profile, allow_pickle=False))

    def calibrated(row):
        raw = float(row["raw"])
        expected = low + (high - low) / (1 + math.exp((center - raw) / abs(width)))
        if not math.isclose(float(row["value"]), expected, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{row['side']} CVQA calibration: expected {expected}")
        return raw

    sides = defaultdict(list)
    for row in report["samples"]:
        if row["metric"] == "cvqa-hdr-nr" and row["status"] == "ok":
            sides[row["side"]].append(calibrated(row))
    for row in report["summaries"]:
        if row["metric"] == "cvqa-hdr-nr" and row["status"] == "ok":
            raw = torch.as_tensor(sides[row["side"]], dtype=torch.float32, device="cpu")
            check(calibrated(row), raw.mean().item(), "CVQA raw pool")


def main():
    if sys.argv[1:] == ["--frame-ipc-worker"]:
        return relay()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvqa-profile", type=Path, help="verify raw pooling and calibration using NR_HDR_VQA.npy")
    parser.add_argument("replies", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    with args.replies.open(encoding="ascii") as source:
        ready, jobs = read_replies(source)
    for path in args.reports:
        try:
            report = read_report(path)
            count = validate(report, ready, jobs)
            if args.cvqa_profile:
                validate_cvqa(report, args.cvqa_profile)
        except (ValueError, KeyError, TypeError, IndexError, OSError, ImportError, ArithmeticError, csv.Error) as exc:
            parser.error(f"{path}: {exc}")
        print(f"PASS {path} ({len(report['samples'])} samples, {count} QCS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
