#!/usr/bin/env python3
"""Exercise ownership on a real pinned libvmaf registration failure boundary."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
config = dict(line.split(" := ", 1) for line in subprocess.check_output(
    ["bash", str(ROOT / "scripts/make_config.sh"), "cpu"], text=True).splitlines() if " := " in line)
assert config["CPU_HAS_VMAF"] == "1", "pinned libvmaf required"
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "cambi_registration"
    compiler = shlex.split(config["CPU_CXX"])
    compiler.extend(f for f in shlex.split(config["CPU_CXXFLAGS"]) if f != "-O3")
    compiler.append("-O1")
    symbols = ("vmaf_use_feature", "vmaf_feature_dictionary_free")
    cambi = ROOT / "src/cambi.cpp"
    if sys.platform == "darwin":
        # Apple ld lacks --wrap. Redirect only the calls from cambi.cpp,
        # leaving the real library available to the fault injection test.
        obj = Path(tmp) / "cambi.o"
        redirects = [f"-D{name}=__wrap_{name}" for name in symbols]
        subprocess.run([*compiler, *redirects, "-c", cambi, "-o", obj], cwd=ROOT, timeout=100, check=True)
        cambi = obj
        wrappers = [f"-D__real_{name}={name}" for name in symbols]
    else:
        wrappers = [f"-Wl,--wrap={name}" for name in symbols]
    subprocess.run([*compiler, *wrappers, ROOT / "scripts/test_cambi_registration.cpp",
                    cambi, ROOT / "src/yuv_io.cpp",
                    "-o", str(exe), *shlex.split(config["CPU_LINK_LIBS"])],
                   cwd=ROOT, timeout=100, check=True)
    subprocess.run([str(exe)], timeout=30, check=True)
