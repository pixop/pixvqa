"""One HDR-ChipQA feature stream for one visual side, using the pinned upstream extractor."""
from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import types

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_frame import failure, run
from pixvqa_hdr_chipqa import FEATURE_DIM, PINNED_UPSTREAM_COMMIT, SCALER_SHA256, SVR_SHA256
from pixvqa_hdr_chipqa.inference import git_revision, predict_from_npy, validate_repo


def load(repo, threads):
    validate_repo(repo)
    if git_revision(repo) != PINNED_UPSTREAM_COMMIT or subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "hdr_chipqa.py", "ChipQA", "utils"]
    ).returncode:
        raise RuntimeError("HDR-ChipQA requires the pinned upstream checkout")
    import pixvqa_hdr_chipqa.numpy_legacy_shim  # noqa: F401
    import cv2
    from pixvqa_hdr_chipqa import feature_accel_shim

    cv2.setNumThreads(threads or min(4, os.cpu_count() or 1))
    # Resolve the nested ChipQA_tmp namespace without writing into the
    # upstream checkout or requiring permission to create symlinks.
    pkg = types.ModuleType("ChipQA")
    pkg.__path__ = [str(repo / "ChipQA" / "ChipQA_tmp")]
    sys.modules["ChipQA"] = pkg
    sys.path.insert(0, str(repo))
    feature_accel_shim.install()
    spec = importlib.util.spec_from_file_location("hdr_chipqa", repo / "hdr_chipqa.py")
    module = importlib.util.module_from_spec(spec)
    # The upstream module parses command-line options during import.
    sys.argv = [str(repo / "hdr_chipqa.py")]
    spec.loader.exec_module(module)
    return module


def memory():
    from pixvqa_device import peak_rss_bytes
    return dict(rss=peak_rss_bytes() or 0, allocated=0, reserved=0)


class Frames:
    """Replace only the extractor's file reader. Each call acknowledges the preceding frame."""

    def __init__(self, source, reply):
        self.source = source
        self.reply = reply
        self.count = 0
        self.complete = False

    def read(self, filename, index, height, width, depth):
        import numpy as np

        self.reply("OK")
        command = self.source.readline()
        if command == f"FINISH {self.count}\n".encode() and self.count >= 5:
            self.complete = True
            # The pinned extractor catches EOF in yuv_read and pools the
            # features collected so far, including an incomplete spatial tail.
            raise EOFError()
        if command != b"YUV\n" or index != self.count:
            raise ValueError("unexpected HDR-ChipQA frame")
        pixels = width * height
        # The coordinator's native uint16 planes hold limited 8- or 10-bit codes.
        block = self.source.read(pixels * 3)
        if len(block) != pixels * 3:
            raise EOFError("short HDR-ChipQA frame")
        data = np.frombuffer(block, dtype=np.uint16)
        if depth == 8:
            data = data.astype(np.uint8)
        y = data[:pixels].reshape(height, width)
        uv = data[pixels:].reshape(2, height // 2, width // 2).repeat(2, axis=1).repeat(2, axis=2)
        self.count += 1
        return y, uv[0], uv[1]


def serve(args, source, reply):
    try:
        repo = Path(args.repository).resolve()
        module = load(repo, args.threads)
        import numpy as np

        reply("LOADED", device="cpu", fallback="none", revision=PINNED_UPSTREAM_COMMIT,
              checkpoint=SVR_SHA256, scaler=SCALER_SHA256, **memory())
        command, w, h, bits, color = source.readline().decode("ascii").split()
        width, height, depth = int(w), int(h), int(bits)
        if (command != "START" or color not in ("BT709", "BT2020") or depth not in (8, 10)
                or min(width, height) < 52 or (width | height) % 2 or width * height > 4096 * 2160):
            raise ValueError("invalid input format")
        frames = Frames(source, reply)
        module.yuv_read = frames.read
        features = io.BytesIO()

        def save(record, destination):
            vector = record["features"]
            if not frames.complete or vector.shape != (FEATURE_DIM,) or not np.isfinite(vector).all():
                raise ValueError("incomplete or nonfinite HDR-ChipQA features")
            np.save(features, vector, allow_pickle=False)

        # The upstream function checks for an existing input and absent
        # output. Both I/O hooks are in memory, even on cancellation.
        module.joblib = types.SimpleNamespace(dump=save)
        module.hdrchipqa_fromvid(__file__, "", width, height, 1000001, depth, color)
        score, _ = predict_from_npy(features.getvalue(), repo, args.inference)
        reply("VALUE", value=score, **memory())
        return 0
    except Exception as exc:
        reply("ERROR", reason=failure(exc, "hdr-chipqa"))
        return 1


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__, assets=("repository", "inference")))
