"""Private persistent SimpleVQA process for the FIPC frame coordinator."""
from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_frame import failure, memory, read_rgb, run
from pixvqa_simplevqa import PINNED_CHECKPOINT_SHA256, PINNED_COMMIT, SLOWFAST_SHA256
from pixvqa_simplevqa.stream import Model, Timeline


def serve(args, source, reply):
    try:
        from PIL import Image
        model = Model(Path(args.repository), Path(args.checkpoint), args.device, args.threads)
    except Exception as exc:
        reply("ERROR", reason=failure(exc, "simplevqa"))
        return 1
    reply("LOADED", device=model.device.type, fallback=model.fallback, revision=PINNED_COMMIT,
          checkpoint=PINNED_CHECKPOINT_SHA256, backbone=SLOWFAST_SHA256, **memory(model.device))

    sides = {}
    while True:
        line = source.readline(65)
        if not line:
            return 0
        if not line.endswith(b"\n") or len(line) > 64:
            raise ValueError("invalid input header")
        op, *fields = line.split()
        if op == b"START":
            step, = fields
            sides = {side: Timeline(int(step), model) for side in (b"left", b"right")}
            reply("OK")
        elif op == b"RESET":
            sides.clear()
            reply("OK")
        elif op == b"RGB":
            side, index, w, h = fields
            width, height = int(w), int(h)
            data = read_rgb(source, width, height)
            try:
                sides[side].push(int(index), Image.frombytes("RGB", (width, height), data))
                reply("OK")
            except Exception as exc:
                sides.pop(side, None)
                reply("ERROR", reason=failure(exc, "simplevqa"))
            finally:
                del data
        elif op == b"FINISH":
            side, count = fields
            try:
                score = sides.pop(side).finish(int(count))
                reply("VALUE", value=score, **memory(model.device))
            except Exception as exc:
                reply("ERROR", reason=failure(exc, "simplevqa"))
        else:
            raise ValueError("unknown SimpleVQA command")


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__))
