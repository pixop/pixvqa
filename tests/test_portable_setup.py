"""Offline checks for the packaged optional installer. No Python packages required."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("packaging", "examples", "python")]

import install_ai as setup
from pixvqa_sources import verified_export


class PortableSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_scheduler_without_linux_telemetry(self):
        from pixvqa_scheduler.admission import optional_admission

        stderr = io.StringIO()
        with (patch.object(sys, "platform", "darwin"),
              patch.dict(os.environ, {"PIXVQA_SCHEDULER_ADMISSION": "1", "PIXVQA_SCHEDULER_ADMISSION_SKIP": "0"}),
              patch("pixvqa_scheduler.admission.acquire") as acquire,
              redirect_stderr(stderr), optional_admission("simplevqa") as lease):
            self.assertIsNone(lease)
            acquire.assert_not_called()
        self.assertIn("without", stderr.getvalue())

    def test_existing_config(self):
        config = self.root / "learned_metrics.local.toml"
        with patch.object(setup, "CONFIG", config):
            setup.configure()
            first = config.read_bytes()
            setup.configure()
            self.assertEqual(config.read_bytes(), first)
            config.write_text("[learned]\npython = 'custom'\n")
            with self.assertRaisesRegex(RuntimeError, "custom"):
                setup.configure()
            self.assertIn("python = 'custom'", config.read_text())

    def test_retry_and_reuse(self):
        path = self.root / "model.pth"
        path.write_bytes(b"damaged")
        digest = hashlib.sha256(b"model").hexdigest()
        url = "https://example.invalid/model"

        def incomplete(*args):
            args[-2].write_bytes(b"half")
            raise TimeoutError

        with patch.object(setup, "run", side_effect=incomplete):
            with self.assertRaises(TimeoutError):
                setup.fetch(path, digest, url)
        self.assertEqual(list(self.root.iterdir()), [path])
        with patch.object(setup, "run", side_effect=lambda *args: args[-2].write_bytes(b"wrong")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                setup.fetch(path, digest, url)
        self.assertEqual(path.read_bytes(), b"damaged")
        with patch.object(setup, "run", side_effect=lambda *args: args[-2].write_bytes(b"model")) as download:
            setup.fetch(path, digest, url)
            setup.fetch(path, digest, url)
            download.assert_called_once()
        self.assertEqual(path.read_bytes(), b"model")

    def test_export_verification(self):
        files = {"module.py": hashlib.sha256(b"source").hexdigest()}
        module = self.root / "module.py"
        module.write_bytes(b"source")
        self.assertFalse(verified_export(self.root, "revision", files, set()))
        (self.root / ".pixvqa-revision").write_text("revision")
        self.assertTrue(verified_export(self.root, "revision", files, set()))
        with self.assertRaisesRegex(ValueError, "revision"):
            verified_export(self.root, "other", files, set())
        module.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "source"):
            verified_export(self.root, "revision", files, set())
        module.write_bytes(b"source")
        (self.root / "another.py").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            verified_export(self.root, "revision", files, set())

    def test_one_failed_model_does_not_block_others(self):
        def download(metric):
            if metric == "cvqa-hdr-nr":
                raise OSError("network down")
            return self.root

        (self.root / "env").mkdir()
        with (patch.object(setup, "AI", self.root), patch.object(setup, "assets", side_effect=download),
              patch.object(setup, "dependencies"), patch.object(setup, "run"), patch.object(setup, "fetch"),
              patch.object(setup, "score", return_value=3.0) as score,
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            self.assertNotEqual(setup.install(), 0)
        self.assertEqual([call.args[0] for call in score.call_args_list], ["simplevqa", "cvvdp", "hdr-chipqa"])


if __name__ == "__main__":
    unittest.main()
