"""One HDR-ChipQA feature stream for one visual side, using the pinned upstream extractor."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import types

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixvqa_frame import failure, run
from pixvqa_hdr_chipqa import PINNED_UPSTREAM_COMMIT, SCALER_NAME, SCALER_SHA256, SVR_NAME, SVR_SHA256
from pixvqa_sources import CHIPQA, verified_export
from pixvqa_hdr_chipqa.inference import git_revision, validate_repo


def load(repo):
    validate_repo(repo)
    if not verified_export(repo, PINNED_UPSTREAM_COMMIT, CHIPQA, {SCALER_NAME, SVR_NAME}) and (
        git_revision(repo) != PINNED_UPSTREAM_COMMIT or subprocess.run(
            ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "hdr_chipqa.py", "ChipQA", "utils"]
        ).returncode
    ):
        raise RuntimeError("HDR-ChipQA requires the pinned upstream checkout")
    import pixvqa_hdr_chipqa.numpy_legacy_shim  # noqa: F401
    import cv2
    from pixvqa_hdr_chipqa import feature_accel_shim

    cv2.setNumThreads(1)  # Spatial tasks share the side's thread budget.
    # Resolve the nested ChipQA_tmp namespace without writing into the
    # upstream checkout or requiring permission to create symlinks.
    pkg = types.ModuleType("ChipQA")
    pkg.__path__ = [str(repo / "ChipQA" / "ChipQA_tmp")]
    sys.modules["ChipQA"] = pkg
    sys.path.insert(0, str(repo))
    feature_accel_shim.install()
    spec = importlib.util.spec_from_file_location("hdr_chipqa", repo / "hdr_chipqa.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Numba resolves the kernel by module name at first use.
    # The upstream module parses command-line options during import.
    argv = sys.argv
    try:
        sys.argv = [str(repo / "hdr_chipqa.py")]
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


def memory():
    from pixvqa_device import peak_rss_bytes
    return dict(rss=peak_rss_bytes() or 0, allocated=0, reserved=0)


def jobs(module, regression, args, source, reply):
    import math
    import numpy as np
    from pixvqa_hdr_chipqa.stream import Stream, temporal

    # Compile the pinned Numba kernel once, also for explicit PRELOAD.
    temporal(module, np.zeros((5, 26, 26)))
    if regression.stdout.readline().strip() != b"READY":
        raise RuntimeError("HDR-ChipQA regressor did not start")
    # Release unused CPU buffers between jobs when glibc provides
    # malloc_trim. Otherwise a 4K run can leave gigabytes in idle heaps.
    trim = None
    if sys.platform.startswith("linux"):
        import ctypes
        try:
            trim = ctypes.CDLL(None).malloc_trim
        except (AttributeError, OSError):
            pass

    reply("LOADED", device="cpu", fallback="none", revision=PINNED_UPSTREAM_COMMIT,
          checkpoint=SVR_SHA256, scaler=SCALER_SHA256, **memory())
    stream = None
    for line in iter(source.readline, b""):
        try:
            op, *fields = line.decode("ascii").split()
            if op == "RESET":
                if stream:
                    stream.close()
                    stream = None
                if trim is not None:
                    trim(ctypes.c_size_t(0))
            elif op == "START" and stream is None:
                w, h, depth, color, *budget = fields
                threads = int(budget[0]) if budget else (args.threads or 4)
                stream = Stream(module, int(w), int(h), int(depth), color, threads)
            elif op == "YUV" and stream:
                stream.append(source.read(stream.size))
            elif op == "FINISH" and stream:
                features = stream.finish(int(fields[0]))
                stream.close()
                stream = None
                regression.stdin.write(features.astype(np.float64, copy=False).tobytes())
                regression.stdin.flush()
                score = float(regression.stdout.readline())
                if not math.isfinite(score):
                    raise ValueError("nonfinite HDR-ChipQA prediction")
                reply("VALUE", value=score, **memory())
                continue
            else:
                raise ValueError("unexpected HDR-ChipQA command")
            reply("OK")
        except Exception as exc:
            if stream:
                stream.close()
                stream = None
            reply("ERROR", reason=failure(exc, "hdr-chipqa"))
            if regression.poll() is not None:
                return 1
    return 0


def serve(args, source, reply):
    try:
        repo = Path(args.repository).resolve()
        script = Path(__file__).with_name("inference.py")
        with subprocess.Popen([args.inference, "-I", "-B", str(script), str(repo)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as regression:
            return jobs(load(repo), regression, args, source, reply)
    except Exception as exc:
        reply("ERROR", reason=failure(exc, "hdr-chipqa"))
        return 1


if __name__ == "__main__":
    raise SystemExit(run(serve, __doc__, assets=("repository", "inference")))
