"""FastAPI WebSocket service for the remote GPU host."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from .decode import decode_jpeg
from .models import Models, model_arguments
from .protocol import HEADER, MAX_CONTROL_BYTES, MAX_MESSAGE_BYTES, encode_masks, unpack_frame


LOGGER = logging.getLogger(__name__)


def analyze(pour, jpeg):
    frame = decode_jpeg(jpeg)
    result, masks = pour.analyze(frame)
    if masks:
        result["masks"] = encode_masks(masks)
    return result


def create_app(load_models):
    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference") as executor:
            app.state.models = await loop.run_in_executor(executor, load_models)
            app.state.executor = executor
            yield

    app = FastAPI(lifespan=lifespan)

    @app.websocket("/measure")
    async def measure(socket: WebSocket):
        await socket.accept()
        pour = None
        last_frame_id = -1
        loop = asyncio.get_running_loop()
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return

                if message.get("text") is not None:
                    try:
                        raw = message["text"]
                        if len(raw) > MAX_CONTROL_BYTES:
                            raise ValueError
                        control = json.loads(raw)
                        if not isinstance(control, dict):
                            raise ValueError
                        command = control.get("type")
                        diagnostics = control.get("diagnostics", False)
                        if command not in ("start", "reset", "stop") or type(diagnostics) is not bool:
                            raise ValueError
                        if command == "reset" and pour is None:
                            raise ValueError
                    except ValueError:
                        await socket.send_json({"type": "error", "reason": "Invalid session control"})
                        continue

                    if command == "start":
                        pour = app.state.models.new_pour(diagnostics)
                        last_frame_id = -1
                    elif command == "reset":
                        pour.reset()
                    await socket.send_json({"type": command})
                    if command == "stop":
                        await socket.close()
                        return
                    continue

                try:
                    binary = message["bytes"]
                    frame_id, capture_ns, jpeg = unpack_frame(binary)
                except ValueError as exc:
                    if len(binary) < HEADER.size:
                        await socket.send_json({"type": "error", "reason": str(exc)})
                    else:
                        frame_id, capture_ns = HEADER.unpack_from(binary)
                        await socket.send_json({
                            "type": "result", "frame_id": frame_id, "capture_ns": capture_ns,
                            "status": "unavailable", "reason": str(exc),
                        })
                    continue

                try:
                    if pour is None or frame_id <= last_frame_id:
                        raise ValueError("Start a session and send strictly increasing frame IDs")
                    last_frame_id = frame_id
                    result = await loop.run_in_executor(app.state.executor, analyze, pour, jpeg)
                except ValueError as exc:
                    result = {"status": "unavailable", "reason": str(exc)}
                except Exception:
                    LOGGER.exception("Inference failed for frame %s", frame_id)
                    result = {"status": "unavailable", "reason": "Inference failed on the server"}
                await socket.send_json({
                    "type": "result", "frame_id": frame_id, "capture_ns": capture_ns, **result,
                })
        except WebSocketDisconnect:
            return

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app(lambda: Models(args.translab, args.translab_config, args.unet, args.device))
    uvicorn.run(
        app, host=args.host, port=args.port, ws="websockets",
        ws_max_size=MAX_MESSAGE_BYTES, ws_max_queue=1, ws_per_message_deflate=False,
    )


if __name__ == "__main__":
    main()
