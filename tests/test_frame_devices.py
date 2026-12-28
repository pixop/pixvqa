"""No Torch install or hardware required for policy tests."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pixvqa_device import DeviceError, available_devices, device_record, resolve_device, resolve_frame_device
from pixvqa_frame import model_binding


def runtime(cuda=False, mps=False):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        version=SimpleNamespace(cuda=None), __version__="stub", get_num_threads=lambda: 2,
    )


class DeviceTests(unittest.TestCase):
    @patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
    def test_mps_is_explicit_only_for_frame_models(self):
        mac = runtime(mps=True)
        self.assertEqual(resolve_frame_device("mps", mac), "mps")
        self.assertEqual(resolve_frame_device("auto", mac), "cpu")
        self.assertEqual(resolve_frame_device("auto", runtime(cuda=True, mps=True)), "cuda")
        with self.assertRaises(DeviceError):
            resolve_frame_device("gpu", mac)
        with self.assertRaises(DeviceError):
            resolve_frame_device("mps", runtime(cuda=True))
        with self.assertRaises(DeviceError):
            resolve_device("mps", mac)  # file adapter
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            with self.assertRaises(DeviceError):
                resolve_frame_device("mps", mac)

    def test_binding_keeps_policy_separate_from_fallback(self):
        cpu = SimpleNamespace(type="cpu")
        with patch.dict(sys.modules, torch=runtime(mps=True)):
            self.assertEqual(model_binding("cpu", cpu, "none"),
                             {"device": "cpu", "fallback": "no-accelerator", "auto-reuse": "yes"})
            self.assertEqual(model_binding("mps", SimpleNamespace(type="mps"), "none")["auto-reuse"], "no")
        with patch.dict(sys.modules, torch=runtime(cuda=True)):
            self.assertEqual(model_binding("cpu", cpu, "none")["auto-reuse"], "no")
            self.assertEqual(model_binding("auto", cpu, "out-of-memory"),
                             {"device": "cpu", "fallback": "out-of-memory", "auto-reuse": "yes"})

    def test_explicit_accelerators_never_choose_cpu(self):
        for req in ("cuda", "gpu", "mps"):
            with self.assertRaises(DeviceError):
                resolve_device(req, runtime(), qualified=("cpu", "cuda", "mps"))
        self.assertEqual(resolve_device("auto", runtime(cuda=True), qualified=("cpu",)), "cpu")
        self.assertEqual(resolve_device("gpu", runtime(cuda=True), qualified=("cuda", "cpu")), "cuda")
        self.assertEqual(resolve_device("cpu", runtime(cuda=True)), "cpu")

    def test_apple_visibility_and_qualification(self):
        torch = runtime(mps=True)
        self.assertEqual(available_devices(torch), ("cpu", "mps"))
        self.assertEqual(resolve_device("auto", torch), "cpu")
        with self.assertRaises(DeviceError):
            resolve_device("mps", torch, qualified=("cpu", "cuda"))
        for req in ("auto", "mps", "gpu"):
            self.assertEqual(resolve_device(req, torch, qualified=("cpu", "mps")), "mps")
        self.assertTrue(device_record("auto", "cpu", torch)["mps_available"])

    def test_missing_and_broken_accelerators(self):
        self.assertEqual(available_devices(None), ("cpu",))
        torch = runtime(cuda=True)
        torch.version.hip = "stub"
        self.assertEqual(available_devices(torch), ("cpu",))

        def broken():
            raise RuntimeError("driver unavailable")

        torch.backends.mps.is_available = broken
        self.assertEqual(resolve_device("auto", torch, qualified=("cpu", "mps")), "cpu")
        with self.assertRaises(DeviceError):
            resolve_device("auto", torch, qualified=("mps",))


if __name__ == "__main__":
    unittest.main()
