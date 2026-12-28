"""Private persistent SimpleVQA process for the FIPC frame coordinator."""
from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_frame import failure, memory, model_binding, read_rgb, run
from pixvqa_simplevqa import PINNED_CHECKPOINT_SHA256, PINNED_COMMIT, SLOWFAST_SHA256
from pixvqa_simplevqa.stream import Model, Timeline


def serve(args, source, reply):
    try:
        from PIL import Image
        model = Model(Path(args.repository), Path(args.checkpoint), args.device, args.threads)
    except Exception as exc:
        reply("ERROR", reason=failure(exc, "simplevqa"))
        return 1
    reply("LOADED", **model_binding(args.device, model.device, model.fallback), revision=PINNED_COMMIT,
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
            step, *mode = fields
            if mode and mode != [b"fixed"]:
                raise ValueError("invalid SimpleVQA mode")
            sides = {side: Timeline(int(step), model, fixed=bool(mode)) for side in (b"left", b"right")}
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
        elif op in (b"FINISH", b"TRACE"):
            side, count = fields
            timeline = sides.pop(side)
            try:
                score = timeline.finish(int(count))
                stats = memory(model.device)
                if op == b"TRACE":
                    # Stay well below the 4096-byte control-record limit,
                    # including long captures. All values come from the
                    # same FP32 regression outputs used for torch.mean.
                    for offset in range(0, len(timeline.logits), 64):
                        batch = timeline.logits[offset:offset+64]
                        reply("LOGITS", offset=offset, values=",".join(map(str, batch)))
                reply("VALUE", value=score, **stats)
            except Exception as exc:
                reply("ERROR", reason=failure(exc, "simplevqa"))
            finally:
                del timeline
        else:
            raise ValueError("unknown SimpleVQA command")


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__))
