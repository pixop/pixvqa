"""File CLI option handling, with no external models or Python dependencies."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(os.environ["PIXVQA_BIN"]).resolve()
VIDEO = Path(__file__).resolve().parents[1] / "samples/dist_hevc.mp4"
ADAPTER = """
import json, os, sys
with open("calls.jsonl", "a", encoding="utf-8") as log:
    print(json.dumps({"args": sys.argv[1:],
                      "admit": os.getenv("PIXVQA_SCHEDULER_ADMISSION"),
                      "interval": os.getenv("PIXVQA_CVQA_NR_SAMPLE_INTERVAL_SEC"),
                      "chunk": os.getenv("PIXVQA_CVQA_NR_CHUNK_SIZE_SEC")}), file=log)
if "--protocol" in sys.argv:
    print("pixvqa-protocol 1")
    if "--interpretation" in sys.argv:
        print("pixvqa-value jod 9")
    else:
        print("pixvqa-value quality_score 3")
    print("pixvqa-end")
else:
    print("{}")
"""


class CliOptions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.log = self.root / "calls.jsonl"
        self.raw = self.root / "test.RAW"
        self.raw.write_bytes(bytes(16 * 16 * 3 * 10))
        for name in ("simplevqa", "cvqahdr", "hdr_chipqa", "cvvdp"):
            (self.root / f"pixvqa_{name}.py").write_text(ADAPTER, encoding="utf-8")

    def cli(self, metrics, *args, test=VIDEO, ref=None, error=None):
        command = [BINARY, "--metrics", metrics, "-t", test]
        if ref:
            command.extend(["-r", ref])
        for metric in metrics.split(","):
            key = "cvqahdr" if metric == "cvqa-hdr-nr" else metric
            command.extend([f"--{key}-python", sys.executable])
            if key != "cvvdp":
                command.extend([f"--{key}-repo", self.root])
            if key in ("cvqahdr", "simplevqa"):
                command.extend([f"--{key}-checkpoint", "model.pth"])
            if key == "cvqahdr":
                command.extend(["--cvqahdr-profile", "model.npy"])
        env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONUTF8="1", PIXVQA_LEARNED_CONFIG="none")
        env.pop("PIXVQA_SCHEDULER_ADMISSION", None)
        self.log.unlink(missing_ok=True)
        result = subprocess.run([*command, *args], cwd=self.root, env=env, timeout=30,
                                capture_output=True, encoding="utf-8", errors="replace")
        if error:
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(error, result.stderr)
            self.assertFalse(self.log.exists(), "an adapter ran before CLI validation")
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        if "," in metrics:
            return calls
        call, = calls
        return call

    def test_sampling_and_scheduler(self):
        for metric in ("cvqa-hdr-nr", "simplevqa"):
            with self.subTest(metric=metric):
                call = self.cli(metric, "--frames", "100", "--fps", "24000/1001",
                                "--scheduler-admission")
                self.assertEqual(call["admit"], "1")
                args = call["args"]
                self.assertEqual(args[args.index("--max-frames") + 1], "100")
                self.assertEqual(args[args.index("--fps") + 1], "24000/1001")
                default = self.cli(metric)
                self.assertIsNone(default["admit"])
                self.assertNotIn("--max-frames", default["args"])
                self.assertNotIn("--fps", default["args"])

    def test_cvvdp_interpretation_is_independent_of_compressed_nr_inputs(self):
        calls = self.cli("cvvdp,simplevqa,hdr-chipqa", "--cvvdp-interpretation", "pq",
                         "--fps", "12", "-n", "100", "--scheduler-admission", ref=VIDEO)
        chipqa = [call for call in calls if "--feature-python" in call["args"]]
        self.assertEqual(len(chipqa), 2)
        for call in chipqa:
            args = call["args"]
            self.assertNotIn("--transfer", args)
            self.assertEqual(args[args.index("--max-frames") + 1], "100")
        simple = [call for call in calls if "--checkpoint" in call["args"]]
        self.assertEqual(len(simple), 2)
        self.assertIn("--check", simple[0]["args"])
        self.assertNotIn("--check", simple[1]["args"])
        for call in simple:
            args = call["args"]
            self.assertEqual(call["admit"], "1")
            self.assertEqual(args[args.index("--max-frames") + 1], "100")
            self.assertEqual(args[args.index("--fps") + 1], "12")

    def test_cvqa_sampling_precision(self):
        call = self.cli("cvqa-hdr-nr", "--cvqa-nr-sample-interval-sec", "1e-7",
                        "--cvqa-nr-chunk-size-sec", "0.99999997")
        self.assertEqual(float(call["interval"]), 1e-7)
        self.assertEqual(float(call["chunk"]), 0.99999997)

    def test_raw_chipqa(self):
        args = self.cli("hdr-chipqa", "-s", "16x16", "-f", "420p:10", "--fps", "24",
                        "--dist-tf", "st2084", "-n", "7", test=self.raw)["args"]
        for flag, value in (("--width", "16"), ("--height", "16"), ("--bit-depth", "10"),
                            ("--fps-num", "24"), ("--transfer", "pq"), ("--max-frames", "7")):
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_transfer_precedence_and_conflicts(self):
        args = self.cli("hdr-chipqa", "--hdr-transfer", "sdr", "--dist-hdr-transfer", "pq")["args"]
        self.assertEqual(args[args.index("--transfer") + 1], "pq")
        for prefix in ("", "ref-", "dist-"):
            tf = f"--{prefix}tf"
            self.cli("hdr-chipqa", tf, "sdr", f"--{prefix}hdr-transfer", "pq", error=tf)
        self.cli("cvvdp", "--ref-tf", "sdr", "--dist-hdr-transfer", "pq",
                 ref=VIDEO, error="overrides disagree")

    def test_sdr_validation_uses_the_test_side(self):
        self.cli("simplevqa", "--ref-hdr-transfer", "pq")
        self.cli("simplevqa", "--hdr-transfer", "pq", "--dist-tf", "sdr")
        self.cli("simplevqa", "--tf", "sdr", "--dist-hdr-transfer", "pq", error="SDR-only")

    def test_inapplicable_options(self):
        for flag, value in (("--decode", "gpu"), ("--threads", "2"), ("--model", "unused.json"),
                            ("--input", "raw"), ("--hdr-range", "full")):
            with self.subTest(option=flag):
                self.cli("simplevqa,cvqa-hdr-nr", flag, value, error=flag)
        self.cli("hdr-chipqa", "--cambi-eotf", "pq", error="--cambi-eotf")
        self.cli("hdr-chipqa", "--cambi-eotf", "auto", error="--cambi-eotf")
        self.cli("hdr-chipqa", "--cambi-window-frames", "12", error="--cambi-window-frames")
        self.cli("hdr-chipqa", "--device", "gpu", error="CPU-only")

    def test_cvvdp_binary(self):
        flags = ["--cvvdp-bin", sys.executable, "--cvvdp-interpretation", "sdr"]
        self.cli("cvvdp", *flags, "-s", "16x16", "-f", "420p:10", "--fps", "24",
                 ref=self.raw, test=self.raw, error="--cvvdp-bin")
        self.cli("cvvdp", *flags, "-s", "960x540", "-f", "420p:10", "--fps", "24",
                 ref=self.raw, error="--cvvdp-bin")
        args = self.cli("cvvdp", *flags, ref=VIDEO)["args"]
        self.assertEqual(args[args.index("--cvvdp-bin") + 1], sys.executable)

    def test_report_collisions(self):
        self.cli("simplevqa,cvqa-hdr-nr", "--simplevqa-output-json", "report.json",
                 "--cvqahdr-output-json", self.root / "report.json", error="report.json")
        self.cli("cvvdp,cvqa-hdr-nr", "--cvvdp-interpretation", "sdr", "--cvvdp-output-json",
                 "result.json", "--cvqahdr-output-json", "result.csv", ref=VIDEO, error="result.csv")
        self.cli("cvvdp", "--cvvdp-interpretation", "sdr", "--cvvdp-output-json", "only.csv",
                 ref=VIDEO, error="only.csv")
        self.cli("hdr-chipqa", "--hdr-chipqa-output-json", self.raw,
                 test=self.raw, error=self.raw.name)
        self.cli("simplevqa", "--simplevqa-output-json", "", error="--simplevqa-output-json")
        if (self.root / "test.raw").exists():
            self.cli("cvvdp", "--cvvdp-interpretation", "sdr", "--cvvdp-output-json",
                     "report.CSV", ref=VIDEO, error="report.csv")
        self.cli("cvvdp", "--cvvdp-interpretation", "sdr", "--cvvdp-output-json",
                 self.raw, ref=self.raw, error=self.raw.name)
        self.cli("simplevqa,cvqa-hdr-nr", "--simplevqa-output-json", "sub/../report.json",
                 "--cvqahdr-output-json", "report.json", error="report.json")


if __name__ == "__main__":
    unittest.main()
