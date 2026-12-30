"""No Torch install or hardware required for policy tests."""
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pixvqa_device import DeviceError, available_devices, device_record, resolve_device, resolve_frame_device
from pixvqa_frame import model_binding, model_commands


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

    def test_model_thread_controls_reset_to_backend_defaults(self):
        from pixvqa_cvqahdr import frame_ipc as cvqa
        from pixvqa_cvvdp import frame_ipc as cvvdp
        from pixvqa_simplevqa import stream as simple

        for adapter, default in ((cvqa, 8), (cvvdp, 4), (simple, 8)):
            torch, cv2, reply = Mock(), Mock(), Mock()
            cv2.getNumThreads.side_effect = [1, 3, 4]
            commands = io.BytesIO(b"THREADS 1\nSTART\nTHREADS 3\nTHREADS 0\n")
            with patch.dict(sys.modules, torch=torch, cv2=cv2), patch("os.cpu_count", return_value=16):
                self.assertEqual(list(model_commands(commands, reply, adapter.set_threads)), [b"START\n"])
            self.assertEqual(torch.set_num_threads.call_args_list, [call(1), call(3), call(default)])
            self.assertEqual(reply.call_args_list, [call("OK")]*3)
            if adapter is cvqa:
                self.assertEqual(cv2.setNumThreads.call_args_list, [call(1), call(3), call(4)])

    def test_cvqa_disables_unbounded_opencv_parallelism(self):
        from pixvqa_cvqahdr import frame_ipc as cvqa

        # GCD reports the machine-wide pool even after a smaller positive request.
        torch, cv2 = Mock(), Mock()
        cv2.getNumThreads.return_value = 8
        with patch.dict(sys.modules, torch=torch, cv2=cv2), patch("os.cpu_count", return_value=8):
            for budget in (1, 3, 8, 0):
                cvqa.set_threads(budget)
        self.assertEqual(cv2.setNumThreads.call_args_list,
                         [call(1), call(0), call(3), call(0), call(8), call(4), call(0)])
        self.assertEqual(torch.set_num_threads.call_args_list, [call(1), call(3), call(8), call(8)])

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
