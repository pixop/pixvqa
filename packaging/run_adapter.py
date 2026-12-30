"""Launch a file metric in the extracted package's isolated Python environment."""
from pathlib import Path
import os
import runpy
import sys

share = Path(__file__).resolve().parent
root = share.parents[1]
if Path(sys.prefix).resolve() != root / "ai/env":
    sys.exit("Run the optional AI installer in this PixVQA folder.")
python = share / "python"
sys.path.insert(0, str(python))

from pixvqa_frame import configure_private_runtime, private_dlls

# Child interpreters (the staged SimpleVQA demo and both HDR-ChipQA stages)
# need the same adapters and must leave the verified model exports unchanged.
configure_private_runtime()
os.environ.pop("PYTHONHOME", None)
os.environ.update(PYTHONPATH=str(python), PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
tools = root / "bin"
suffix = ".exe" if os.name == "nt" else ""
os.environ["PIXVQA_FFMPEG_BIN"] = str(tools / ("ffmpeg" + suffix))
os.environ["PIXVQA_FFPROBE_BIN"] = str(tools / ("ffprobe" + suffix))
os.environ["PATH"] = os.pathsep.join(filter(None, (str(tools), str(Path(sys.executable).parent), os.getenv("PATH"))))

module = sys.argv.pop(1)
if module not in ("pixvqa_simplevqa", "pixvqa_cvqahdr", "pixvqa_hdr_chipqa", "pixvqa_cvvdp"):
    sys.exit("Unknown PixVQA adapter")
with private_dlls():
    runpy.run_module(module, run_name="__main__", alter_sys=True)
