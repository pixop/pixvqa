#!/usr/bin/env python3
"""Exercise ownership on a real pinned libvmaf registration failure boundary."""
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
config = dict(line.split(" := ", 1) for line in subprocess.check_output(
    ["bash", str(ROOT / "scripts/make_config.sh"), "cpu"], text=True).splitlines() if " := " in line)
assert config["CPU_HAS_VMAF"] == "1", "pinned libvmaf required"
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "cambi_registration"
    flags = [f for f in shlex.split(config["CPU_CXXFLAGS"]) if f != "-O3"]
    # Recompile the two source units so the exact code under review is wrapped.
    subprocess.run([*shlex.split(config["CPU_CXX"]), *flags, "-O1",
                    str(ROOT / "scripts/test_cambi_registration.cpp"),
                    str(ROOT / "src/cambi.cpp"),
                    str(ROOT / "src/yuv_io.cpp"),
                    "-Wl,--wrap=vmaf_use_feature", "-Wl,--wrap=vmaf_feature_dictionary_free",
                    "-o", str(exe), *shlex.split(config["CPU_LINK_LIBS"])],
                   cwd=ROOT, timeout=100, check=True)
    subprocess.run([str(exe)], timeout=30, check=True)
