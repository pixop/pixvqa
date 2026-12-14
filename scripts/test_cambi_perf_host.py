#!/usr/bin/env python3
"""Compile and run pure CPU tests of the exact CUDA candidate helpers."""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    binary = Path(d) / "cambi_perf_host"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-O2", "-std=c++17",
                    "-I", str(ROOT/"include"), str(ROOT/"scripts/test_cambi_radix_host.cpp"),
                    "-o", str(binary)], check=True, timeout=60)
    subprocess.run([str(binary)], check=True, timeout=30)
