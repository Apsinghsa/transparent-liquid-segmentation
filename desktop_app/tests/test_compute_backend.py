"""Regression tests for DirectML selection and fallback of the whole model pair."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from liquid_level.local_models import CPU_PROVIDER, GPU_PROVIDER, LocalModels
from liquid_level.windows_adapters import Adapter


class Options:
    def add_session_config_entry(self, *_args):
        pass


class Session:
    def __init__(self, provider, run_error=None):
        self.provider = provider
        self.run_error = run_error
        self.fallback_disabled = False

    def get_providers(self):
        return [self.provider]

    def disable_fallback(self):
        self.fallback_disabled = True

    def run(self, _outputs, _inputs):
        if self.run_error:
            raise RuntimeError(self.run_error)
        return [self.provider]


class ComputeBackendTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.assets = Path(folder.name)
        (self.assets / "normalization.json").write_text('{"mean":[0,0,0],"std":[1,1,1]}')
        (self.assets / "translab.onnx").touch()
        (self.assets / "unet.onnx").touch()
        self.opened = []
        self.runtime = SimpleNamespace(
            get_available_providers=lambda: [GPU_PROVIDER, CPU_PROVIDER],
            disable_telemetry_events=lambda: None,
            SessionOptions=Options,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
            InferenceSession=self.create_session,
        )
        self.start_error = False
        self.run_error = False
        self.unusable_adapters = set()
        self.adapters = [
            Adapter(0, "Intel UHD Graphics", 0x8086, 128 << 20, (10, 0)),
            Adapter(1, "NVIDIA GeForce RTX 4060", 0x10DE, 8 << 30, (20, 0)),
        ]
        adapter_probe = patch("liquid_level.local_models.windows_adapters", return_value=self.adapters)
        self.adapter_probe = adapter_probe.start()
        self.addCleanup(adapter_probe.stop)
        module = patch.dict(sys.modules, {"onnxruntime": self.runtime})
        module.start()
        self.addCleanup(module.stop)

    def create_session(self, path, options, providers):
        filename = Path(path).name
        self.opened.append((filename, providers))
        if isinstance(providers[0], tuple):
            self.assertFalse(options.enable_mem_pattern)
            self.assertEqual(options.execution_mode, "sequential")
            if filename == "unet.onnx" and (
                self.start_error or providers[0][1].get("device_id") in self.unusable_adapters
            ):
                # ONNX Runtime may silently initialize its CPU backend instead.
                return Session(CPU_PROVIDER)
            return Session(GPU_PROVIDER, "device removed" if self.run_error else None)
        return Session(CPU_PROVIDER)

    def test_prefers_nvidia_over_the_primary_intel_gpu_for_both_models(self):
        model = LocalModels(self.assets)
        self.assertEqual(model.provider, GPU_PROVIDER)
        self.assertEqual(model.device_name, "NVIDIA GeForce RTX 4060")
        providers = [(GPU_PROVIDER, {"device_id": "1"}), CPU_PROVIDER]
        self.assertEqual(self.opened, [("translab.onnx", providers), ("unet.onnx", providers)])

    def test_uses_the_intel_gpu_when_the_nvidia_gpu_fails_to_start(self):
        self.unusable_adapters.add("1")
        model = LocalModels(self.assets)
        self.assertEqual(model.provider, GPU_PROVIDER)
        self.assertEqual(model.device_name, "Intel UHD Graphics")
        providers = [(GPU_PROVIDER, {"device_id": "0"}), CPU_PROVIDER]
        self.assertEqual(self.opened[-2:], [("translab.onnx", providers), ("unet.onnx", providers)])
        self.assertIn("NVIDIA GeForce RTX 4060", model.provider_note)

    def test_explicit_intel_selection_uses_its_current_adapter_index(self):
        intel = self.adapters[0]
        self.adapter_probe.return_value = [
            self.adapters[1], Adapter(2, intel.name, intel.vendor_id, intel.dedicated_video_memory, intel.luid)
        ]
        model = LocalModels(self.assets, device=intel)
        self.assertEqual(model.device_name, intel.name)
        providers = [(GPU_PROVIDER, {"device_id": "2"}), CPU_PROVIDER]
        self.assertEqual(self.opened, [("translab.onnx", providers), ("unet.onnx", providers)])

    def test_manual_cpu_does_not_probe_or_open_gpu(self):
        self.adapter_probe.side_effect = AssertionError("CPU mode should skip GPU discovery")
        model = LocalModels(self.assets, device=CPU_PROVIDER)
        self.assertEqual(model.provider, CPU_PROVIDER)
        self.assertEqual(self.opened, [("translab.onnx", [CPU_PROVIDER]), ("unet.onnx", [CPU_PROVIDER])])

    def test_removed_manual_gpu_does_not_open_another_adapter(self):
        intel = self.adapters[0]
        self.adapter_probe.return_value = [self.adapters[1]]
        with self.assertRaisesRegex(RuntimeError, "Windows no longer reports this GPU"):
            LocalModels(self.assets, device=intel)
        self.assertEqual(self.opened, [])

    def test_manual_gpu_failure_does_not_switch_devices(self):
        self.run_error = True
        intel = self.adapters[0]
        model = LocalModels(self.assets, device=intel)
        with self.assertRaisesRegex(RuntimeError, "Inference on Intel UHD Graphics failed"):
            model._run("glass", None)
        self.assertEqual(len(self.opened), 2)

    def test_manual_gpu_setup_failure_does_not_switch_devices(self):
        self.unusable_adapters.add("0")
        with self.assertRaisesRegex(RuntimeError, "Intel UHD Graphics could not start"):
            LocalModels(self.assets, device=self.adapters[0])
        self.assertEqual(len(self.opened), 2)

    def test_lets_directml_choose_when_windows_adapter_enumeration_fails(self):
        self.adapter_probe.side_effect = OSError("DXGI unavailable")
        model = LocalModels(self.assets)
        self.assertEqual(model.provider, GPU_PROVIDER)
        self.assertEqual(model.device_name, "")
        self.assertEqual(self.opened[0][1][0], (
            GPU_PROVIDER, {"device_filter": "gpu", "performance_preference": "high_performance"}
        ))

    def test_recreates_both_models_if_one_cannot_start_on_gpu(self):
        self.start_error = True
        model = LocalModels(self.assets)
        self.assertEqual(model.provider, CPU_PROVIDER)
        self.assertEqual(self.opened[-2:], [("translab.onnx", [CPU_PROVIDER]), ("unet.onnx", [CPU_PROVIDER])])
        self.assertIn("DirectML could not start", model.provider_note)

    def test_gpu_runtime_failure_retries_with_both_models_on_cpu(self):
        self.run_error = True
        model = LocalModels(self.assets)
        self.assertEqual(model._run("glass", None), [CPU_PROVIDER])
        self.assertEqual(model.provider, CPU_PROVIDER)
        self.assertEqual(model._run("liquid", None), [CPU_PROVIDER])
        self.assertEqual(self.opened[-2:], [("translab.onnx", [CPU_PROVIDER]), ("unet.onnx", [CPU_PROVIDER])])
        self.assertIn("device removed", model.provider_note)
