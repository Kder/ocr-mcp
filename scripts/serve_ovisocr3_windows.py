"""Loopback OpenAI-compatible OvisOCR3 service for Windows ROCm."""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
import warnings
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ovisocr3_windows_runtime import WindowsOvisOCR3
from PIL import Image, ImageOps

MODEL_ID = "OvisOCR3"
MAX_IMAGE_BYTES = 50 * 1024**2
MAX_IMAGE_PIXELS = 25_000_000
MAX_PROMPT_CHARS = 200_000
MAX_TOKENS = 16_384
MAX_IMAGE_BASE64 = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
MAX_BODY_BYTES = 2 * MAX_IMAGE_BASE64 + 2 * 1024**2
IMAGE_MIME_TYPES = {"data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"}


class RequestError(ValueError):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_image(url: object) -> Image.Image:
    if not isinstance(url, str):
        raise RequestError("An image_url must contain a data URL.")
    mime, delimiter, encoded = url.partition(",")
    if not delimiter or mime not in IMAGE_MIME_TYPES:
        raise RequestError("Use inline base64 PNG, JPEG or WebP images.")
    if len(encoded) > MAX_IMAGE_BASE64:
        raise RequestError("Encoded image exceeds the size limit.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise RequestError("Image exceeds the size limit.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as source:
                if source.width * source.height > MAX_IMAGE_PIXELS or getattr(source, "n_frames", 1) != 1:
                    raise RequestError("Images must be single frame and within the pixel limit.")
                return ImageOps.exif_transpose(source).convert("RGB")
    except RequestError:
        raise
    except (ValueError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise RequestError("The inline image could not be decoded.") from exc


def completion_request(payload: object) -> tuple[list[Image.Image], str, int]:
    if not isinstance(payload, dict):
        raise RequestError("Expected a Chat Completions object.")
    if payload.get("model") != MODEL_ID:
        raise RequestError(f"The configured model is {MODEL_ID}.", HTTPStatus.NOT_FOUND)
    if payload.get("stream") or payload.get("tools") or payload.get("temperature", 0) != 0:
        raise RequestError("This endpoint accepts non-streaming, greedy OCR requests.")
    max_tokens = payload.get("max_tokens", MAX_TOKENS)
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS:
        raise RequestError(f"max_tokens must be an integer from 1 to {MAX_TOKENS}.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        raise RequestError("Provide one user message with images and a prompt.")
    message = messages[0]
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list) or not 2 <= len(content) <= 3:
        raise RequestError("Provide one or two images followed by a text prompt.")
    text_item = content[-1]
    prompt = text_item.get("text") if isinstance(text_item, dict) and text_item.get("type") == "text" else None
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise RequestError("The last content item must contain a bounded text prompt.")
    images = []
    for item in content[:-1]:
        source = item.get("image_url") if isinstance(item, dict) and item.get("type") == "image_url" else None
        if not isinstance(source, dict):
            raise RequestError("Image content must use image_url.")
        images.append(read_image(source.get("url")))
    return images, prompt, max_tokens


class OCRApplication:
    def __init__(self, engine: WindowsOvisOCR3):
        self.engine = engine
        self.gate = threading.Lock()

    def models(self) -> dict:
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}

    def complete(self, payload: object) -> dict:
        with self.gate:
            images, prompt, max_tokens = completion_request(payload)
            text, finish, input_tokens, output_tokens = self.engine.complete(images, prompt, max_tokens)
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }


class OCRHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def send_json(self, status: HTTPStatus, data: dict) -> None:
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True
            print("OvisOCR3 client disconnected before the response was delivered.", file=sys.stderr)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json(status, {"error": {"message": message}})

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self.send_json(HTTPStatus.OK, self.server.application.models())
        else:
            self.send_error_json(HTTPStatus.NOT_FOUND, "Unknown endpoint.")

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error_json(HTTPStatus.NOT_FOUND, "Unknown endpoint.")
            return
        try:
            count = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            count = 0
        if count <= 0 or self.headers.get("Transfer-Encoding"):
            self.send_error_json(HTTPStatus.BAD_REQUEST, "A bounded Content-Length is required.")
            return
        if count > MAX_BODY_BYTES:
            self.send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request exceeds the size limit.")
            return

        try:
            payload = json.loads(self.rfile.read(count))
        except (ValueError, RecursionError):
            self.send_error_json(HTTPStatus.BAD_REQUEST, "Invalid JSON request.")
            return
        try:
            response = self.server.application.complete(payload)
        except RequestError as exc:
            self.send_error_json(exc.status, str(exc))
            return
        except Exception as exc:
            print(f"OvisOCR3 inference raised {type(exc).__name__}.", file=sys.stderr)
            self.send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Local OCR inference failed.")
            return
        self.send_json(HTTPStatus.OK, response)


class OCRHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    application: OCRApplication


def serve_with_mcp(server: OCRHTTPServer, mcp_python: Path, mcp_port: int) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["OVISOCR3_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
    env["OVISOCR3_MODEL"] = MODEL_ID
    env["OVISOCR3_API_KEY"] = ""
    excluded = env.get("NO_PROXY", env.get("no_proxy", ""))
    env["NO_PROXY"] = ",".join(filter(None, (excluded, "127.0.0.1", "localhost")))
    server.timeout = 0.5
    command = [str(mcp_python), "-m", "ocr_mcp", "--host", "127.0.0.1", "--port", str(mcp_port)]
    with subprocess.Popen(command, cwd=repo_root, env=env) as mcp:
        try:
            while mcp.poll() is None:
                server.handle_request()
            return mcp.returncode
        finally:
            if mcp.poll() is None:
                mcp.terminate()
                try:
                    mcp.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    mcp.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8733, help="Loopback model API port.")
    parser.add_argument("--mcp-python", type=Path, help="Also start OCR-MCP with this separate Python interpreter.")
    parser.add_argument("--mcp-port", type=int, default=10859)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/ovisocr3-windows"))
    parser.add_argument("--gpu-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--max-pixels", type=int, default=1536**2)
    parser.add_argument("--fla", action="store_true", help="Use the optional FLA/Triton Windows kernels.")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This companion uses Windows ROCm.")
    if not 1 <= args.port <= 65535 or not 1 <= args.mcp_port <= 65535:
        parser.error("Ports must be in 1..65535.")
    if args.max_pixels < 448**2:
        parser.error("--max-pixels must be at least 200704.")
    mcp_python = args.mcp_python.resolve() if args.mcp_python else None
    if mcp_python is not None and (not mcp_python.is_file() or args.port == args.mcp_port):
        parser.error("--mcp-python requires an existing interpreter and a distinct MCP port.")

    try:
        with OCRHTTPServer(("127.0.0.1", args.port), OCRHandler) as server:
            engine = WindowsOvisOCR3(
                args.model_dir.resolve(),
                args.cache_dir.resolve(),
                max_pixels=args.max_pixels,
                gpu_dtype=args.gpu_dtype,
                fla=args.fla,
            )
            server.application = OCRApplication(engine)
            print(f"OvisOCR3 model API ready at http://127.0.0.1:{args.port}/v1", file=sys.stderr)
            if mcp_python is not None:
                return serve_with_mcp(server, mcp_python, args.mcp_port)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
