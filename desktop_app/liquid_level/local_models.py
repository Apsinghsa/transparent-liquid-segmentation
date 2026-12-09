"""Offline TransLab and U-Net inference using the bundled ONNX models."""

import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from .inference import LIQUID_SIZE, Pour
from .windows_adapters import NVIDIA_VENDOR_ID, windows_adapters


ARTIFACTS = Path(__file__).with_name("_offline_models")
CPU_PROVIDER = "CPUExecutionProvider"
GPU_PROVIDER = "DmlExecutionProvider"
GLASS_WIDTH = 1024
# TransLab's square pooling window requires landscape features narrower than 2:1.
MIN_GLASS_HEIGHT = 560


def cpu_name():
    if sys.platform == "win32":
        import winreg

        try:
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as processor:
                name, _ = winreg.QueryValueEx(processor, "ProcessorNameString")
            if name.strip():
                return f"CPU · {name.strip()}"
        except OSError:
            pass
    return "CPU"


class LocalModels:
    def __init__(self, models_dir=ARTIFACTS, *, device=None):
        import onnxruntime as ort

        paths = [models_dir / name for name in ("translab.onnx", "unet.onnx", "normalization.json")]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing offline model file {path.name}")
        ort.disable_telemetry_events()
        self._runtime = ort
        self._model_paths = {"glass": paths[0], "liquid": paths[1]}
        self._sessions = {}
        self._automatic = device is None
        self.provider = CPU_PROVIDER
        self.device_name = cpu_name()
        self.provider_note = ""
        if self._automatic:
            if GPU_PROVIDER in ort.get_available_providers():
                self._try_gpu()
            else:
                self.provider_note = "DirectML is unavailable in this runtime."
        elif device != CPU_PROVIDER:
            self._use_gpu(device)

        if self.provider == CPU_PROVIDER:
            self._sessions = self._create_sessions(CPU_PROVIDER)
        normalize = json.loads(paths[2].read_text(encoding="utf-8"))
        self.mean = np.asarray(normalize["mean"], dtype=np.float32)
        self.std = np.asarray(normalize["std"], dtype=np.float32)

    def _use_gpu(self, selected):
        try:
            if GPU_PROVIDER not in self._runtime.get_available_providers():
                raise RuntimeError("DirectML is unavailable in this runtime.")
            adapter = next((gpu for gpu in windows_adapters() if gpu.luid == selected.luid), None)
            if adapter is None:
                raise RuntimeError("Windows no longer reports this GPU. Reopen the app to refresh the device list.")
            self._sessions = self._create_sessions(GPU_PROVIDER, {"device_id": str(adapter.index)})
        except Exception as exc:
            raise RuntimeError(f"{selected.name} could not start. {exc}") from exc
        self.provider = GPU_PROVIDER
        self.device_name = adapter.name

    def _try_gpu(self):
        failures = []
        try:
            adapters = windows_adapters()
        except OSError as exc:
            failures.append(f"Could not enumerate Windows GPUs. {exc}")
            candidates = [("", {"device_filter": "gpu", "performance_preference": "high_performance"})]
        else:
            ranked_adapters = sorted(adapters, reverse=True, key=lambda adapter: (
                adapter.vendor_id == NVIDIA_VENDOR_ID, adapter.dedicated_video_memory
            ))
            candidates = [(adapter.name, {"device_id": str(adapter.index)}) for adapter in ranked_adapters]

        for name, options in candidates:
            try:
                self._sessions = self._create_sessions(GPU_PROVIDER, options)
            except Exception as exc:
                failures.append(f"{name or 'DirectML'} could not start. {exc}")
            else:
                self.provider = GPU_PROVIDER
                self.device_name = name
                self.provider_note = "\n".join(failures)
                return

        self.provider_note = "\n".join(["DirectML could not start. Using CPU.", *failures])

    def _create_sessions(self, provider, device=None):
        ort = self._runtime
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = [CPU_PROVIDER]
        if provider == GPU_PROVIDER:
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers.insert(0, (GPU_PROVIDER, device))

        sessions = {}
        for label, path in self._model_paths.items():
            session = ort.InferenceSession(str(path), options, providers=providers)
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"{provider} did not initialize for the {label} model.")
            session.disable_fallback()
            sessions[label] = session
        return sessions

    def _run(self, model, tensor):
        try:
            return self._sessions[model].run(None, {"image": tensor})
        except Exception as exc:
            if self.provider != GPU_PROVIDER:
                raise
            if not self._automatic:
                raise RuntimeError(f"Inference on {self.device_name} failed. {exc}") from exc
            self.provider_note = f"Inference on {self.device_name or 'DirectML'} failed. Using CPU. {exc}"

        # Release both GPU sessions and retry the frame with both models on CPU.
        self._sessions.clear()
        self._sessions = self._create_sessions(CPU_PROVIDER)
        self.provider = CPU_PROVIDER
        self.device_name = cpu_name()
        return self._sessions[model].run(None, {"image": tensor})

    def glass_mask(self, frame):
        height, width = frame.shape[:2]
        scale = GLASS_WIDTH / max(height, width)
        scaled_width = max(1, round(width * scale))
        scaled_height = max(1, round(height * scale))
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        rgb = np.asarray(rgb.resize((scaled_width, scaled_height), Image.Resampling.BILINEAR))
        extra_width = GLASS_WIDTH - scaled_width
        extra_height = max(0, MIN_GLASS_HEIGHT - scaled_height)
        left, top = extra_width // 2, extra_height // 2
        rgb = np.pad(rgb, ((top, extra_height - top), (left, extra_width - left), (0, 0)), mode="edge")
        values = (rgb.astype(np.float32) / np.float32(255) - self.mean) / self.std
        tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None])
        logits, = self._run("glass", tensor)
        logits = logits[0, :, top:top + scaled_height, left:left + scaled_width]
        mask = (logits.argmax(axis=0) == 1).astype(np.uint8)
        return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    def liquid_mask(self, crop):
        bgr = cv2.resize(crop, LIQUID_SIZE)
        tensor = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], dtype=np.float32)
        probabilities, = self._run("liquid", tensor)
        return probabilities[0, 0] > 0.5

    def new_pour(self, diagnostics=False):
        return Pour(self.glass_mask, self.liquid_mask, diagnostics)
