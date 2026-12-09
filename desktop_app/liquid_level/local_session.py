"""Feed the newest camera or replay frame to the app's local inference worker."""

from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal

from .local_models import LocalModels


class LocalWorker:
    """Keep the model instances on one worker across successive pours."""

    def __init__(self, load_models=LocalModels):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="liquid-level")
        self.load_models = load_models
        self._models = None
        self._device = None

    def models(self, device=None):
        if self._models is None or device != self._device:
            self._models = None
            self._models = self.load_models() if device is None else self.load_models(device=device)
            self._device = device
        return self._models

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


class LocalSession(QObject):
    preview = Signal(object)
    result = Signal(object, object)
    status = Signal(str, str)
    backend = Signal(str, str, str)
    finished = Signal(str)

    def __init__(self, capture, worker, diagnostics=False, parent=None, *, device=None):
        super().__init__(parent)
        self.capture = capture
        self.worker = worker
        self.device = device
        self.diagnostics = diagnostics
        self.running = False
        self.loading = None
        self.pending = None
        self._backend = None
        self.error = ""
        self.generation = 0
        self._pour_generation = -1
        self._pour = None
        self.preview_id = -1
        self.preview_shape = None
        self.sent_id = -1
        self.timer = QTimer(self)
        self.timer.setInterval(10)
        self.timer.timeout.connect(self._tick)

    def start(self):
        self.running = True
        self.status.emit("Loading models", "")
        self.loading = self.worker.executor.submit(self.worker.models, self.device)
        self.capture.start()
        self.timer.start()

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.timer.stop()
        self.capture.stop()
        if self.loading is not None:
            self.loading.cancel()
        if self.pending is not None:
            self.pending[2].cancel()
            self.pending = None
        self._clear_result()

    def reset(self):
        if self.running and self.loading is None and not self.error:
            self._reset_pour(self.preview_id)

    def _reset_pour(self, last_id):
        self.generation += 1
        self.sent_id = last_id
        self._clear_result()
        self.status.emit("Finding glass", "")

    def _clear_result(self):
        self.result.emit(None, None)

    def _analyze(self, generation, frame):
        models = self.worker.models(self.device)
        if generation != self._pour_generation:
            self._pour = models.new_pour(self.diagnostics)
            self._pour_generation = generation
        payload, masks = self._pour.analyze(frame.image)
        if masks:
            payload["masks"] = masks
        return payload, models.provider, models.device_name, models.provider_note

    def _show_backend(self, provider, device_name, note):
        if self._backend != (provider, device_name, note):
            self._backend = (provider, device_name, note)
            self.backend.emit(provider, device_name, note)

    def _inference_error(self, exc):
        self.error = str(exc) or type(exc).__name__
        self._clear_result()
        self.status.emit("Inference unavailable", self.error)

    def _show_result(self, frame, payload):
        statuses = {"finding_glass": "Finding glass", "measuring": "Measuring"}
        self.status.emit(statuses.get(payload["status"], "Measurement unavailable"),
                         payload["reason"] or "")
        self.result.emit(frame, payload)

    def _finish(self, error):
        self.stop()
        self.finished.emit(error)

    def _tick(self):
        latest = self.capture.latest()
        if latest is not None and latest.id != self.preview_id:
            if (self.preview_shape is not None and latest.image.shape != self.preview_shape
                    and self.loading is None and not self.error):
                self._reset_pour(latest.id - 1)
            self.preview_id = latest.id
            self.preview_shape = latest.image.shape
            self.preview.emit(latest)

        if self.capture.done.is_set() and self.capture.error:
            self._finish(self.capture.error)
            return

        if self.loading is not None:
            if not self.loading.done():
                return
            try:
                models = self.loading.result()
            except Exception as exc:
                self._inference_error(exc)
            else:
                self._show_backend(models.provider, models.device_name, models.provider_note)
                self.status.emit("Finding glass", "")
            self.loading = None
            self.capture.ready.set()

        if self.pending is not None:
            generation, frame, future = self.pending
            if not future.done():
                return
            self.pending = None
            if generation == self.generation:
                try:
                    payload, provider, device_name, note = future.result()
                except Exception as exc:
                    self._inference_error(exc)
                else:
                    self._show_backend(provider, device_name, note)
                    self._show_result(frame, payload)

        if not self.error and latest is not None and latest.id > self.sent_id:
            self.sent_id = latest.id
            future = self.worker.executor.submit(self._analyze, self.generation, latest)
            self.pending = (self.generation, latest, future)
        elif self.capture.done.is_set():
            self._finish(self.error)
