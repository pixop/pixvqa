"""Exercise the platform's executable locator and binary pipes from outside the install."""
from pathlib import Path
import math
import os
import shutil
import subprocess
import sys
import tempfile

from frame_cvqa import Worker, mock_config
from frame_sequence import sequence
from test_frame_simplevqa import mock_simple


def main(worker, probe, cmake, build, config, vmaf):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        prefix = base / "PixVQA Å 日本"
        target = prefix / "bin"
        stage = base / "stage"
        command = [cmake, "--install", build, "--prefix", stage]
        if config:
            command.extend(["--config", config])
        subprocess.run(command, check=True, timeout=60)
        stage.rename(prefix)
        share = prefix / "share/pixvqa"
        assert not (share / "config/learned_metrics.local.toml").exists()
        assert (share / "config/learned_metrics.example.toml").is_file()
        for module in ("cvqahdr", "simplevqa", "cvvdp", "hdr_chipqa"):
            assert (share / f"python/pixvqa_{module}/frame_ipc.py").is_file()
        assert not list(prefix.rglob("*.pth"))
        assert len(list((share / "model").rglob("*.json"))) == (16 if vmaf == "ON" else 0)
        shutil.copy2(probe, target / probe.name)
        cwd = base / "elsewhere"
        for root, contents in ((prefix / "share/pixvqa", "installed"), (cwd, "unexpected")):
            (root / "model").mkdir(parents=True, exist_ok=True)
            (root / "model/example.json").write_text(contents)
        (cwd / "config").mkdir()
        (cwd / "config/learned_metrics.local.toml").write_text("unexpected")
        subprocess.run([target / probe.name], cwd=cwd, check=True, timeout=10)
        banner = subprocess.check_output([target / worker.name, "--version"], cwd=cwd, timeout=10)
        if banner.startswith(b"pixvqa version "):
            assert b"decode: software" in banner, banner
            version = banner.split()[2]
        else:
            assert b"FIPC/3.5" in banner, banner
            version = banner.split()[1]
        demo = subprocess.check_output(
            [sys.executable, "-I", prefix / "examples/fipc_demo.py", target / worker.name],
            cwd=cwd, timeout=15, text=True)
        for metric in ("psnr", "xpsnr"):
            trace = [line for line in demo.splitlines() if line.startswith(metric + " ")]
            assert len(trace) == 3 and trace[0] == f"{metric} frame 0 = inf", demo
            assert trace[1].startswith(f"{metric} frame 1 = ") and math.isfinite(float(trace[1].split()[-1])), demo
            pooled, qcs = trace[2].split("  QCS = ")
            assert pooled.startswith(f"{metric} pooled = ") and math.isfinite(float(pooled.split()[-1])), demo
            assert 0 <= float(qcs) <= 100, demo

        fixture = Path(__file__).parent / "fixtures" / "fipc35.golden"
        request = b"".join((s[2:] + "\n").encode() if s[0] == ">" else bytes.fromhex(s[2:])
                           for s in fixture.read_text().splitlines() if s[0] in ">#")
        result = subprocess.run([target / worker.name, "--frame-ipc-worker"], input=request,
                                env={**os.environ, "PIXVQA_LEARNED_CONFIG": "none"},
                                cwd=cwd, stdout=subprocess.PIPE, check=True, timeout=10)
        ready = result.stdout.splitlines()[0].split()
        assert b"version=" + version in ready
        for name in (b"vmaf", b"cambi"):
            description = next(row for row in result.stdout.splitlines() if b"METRIC name=" + name + b" " in row)
            assert (b",unavailable " not in description) == (vmaf == "ON")
        final = next(s[2:] for s in fixture.read_text().splitlines() if s.startswith("< FIPC/3 DONE "))
        if not result.stdout.endswith((final + "\n").encode()):
            raise RuntimeError(result.stdout)
        # Exercise the actual model loader after moving to a Unicode path.
        if vmaf == "ON":
            black = bytes(1920 * 1080 * 6)
            with Worker("none", binary=target / worker.name) as process:
                records = sequence(process, 1920, 1080, 2, lambda i, side: black,
                                   transfers=("hlg", "pq"), metrics="vmaf", threads=2)
                assert records[-1]["status"] == "ok", records
                assert any(r["op"] == "SUMMARY" and r["metric"] == "vmaf" for r in records), records

        # Discover both the installed script and the config, despite hostile
        # files with the same names in the media directory.
        (share / "python").rename(share / "real-adapters")
        (share / "python").mkdir()
        mock_config(share / "python")
        mock_simple(share / "python")
        metrics = ("cvqa-hdr-nr", "simplevqa")
        (share / "config/learned_metrics.local.toml").write_text(
            "".join(f"[{m}]\nrepository = '../python'\npython = '{sys.executable}'\n" for m in metrics),
            encoding="utf-8")
        env = {**os.environ, "PIXVQA_LEARNED_CONFIG": "", "PIXVQA_CVQAHDR_PYTHON": "",
               "PIXVQA_SIMPLEVQA_PYTHON": ""}
        request = "".join(f"FIPC/3 PRELOAD id=0 metric={m} device=cpu threads=1 nr-sides=both\n" for m in metrics)
        result = subprocess.run([target / worker.name, "--frame-ipc-worker"], input=(request + "FIPC/3 QUIT\n").encode(),
                                cwd=cwd, env=env, stdout=subprocess.PIPE, check=True, timeout=10)
        for metric in metrics:
            if f"FIPC/3 MODEL id=0 metric={metric} device=cpu ".encode() not in result.stdout:
                raise RuntimeError(result.stdout)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
