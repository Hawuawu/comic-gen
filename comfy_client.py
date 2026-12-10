"""Python client for the local ComfyUI HTTP and WebSocket API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import websocket

from comic_gen.workflow import load_workflow_template, render_workflow

ProgressCallback = Callable[[int, int, str | None], None]


class ComfyUIError(RuntimeError):
    """Base error raised by the ComfyUI client."""


class ComfyUIConnectionError(ComfyUIError):
    """Raised when ComfyUI cannot be reached at the configured host/port."""


class ComfyUIExecutionError(ComfyUIError):
    """Raised when ComfyUI rejects or fails while executing a workflow."""


class ComfyUITimeoutError(ComfyUIError):
    """Raised when waiting for a ComfyUI prompt exceeds the configured timeout."""


@dataclass(frozen=True)
class ComfyUIConfig:
    """Connection settings for a ComfyUI server."""

    host: str = "127.0.0.1"
    port: int = 8188
    scheme: str = "http"
    timeout: float = 300.0
    poll_interval: float = 0.5

    @property
    def base_url(self) -> str:
        """Return the HTTP(S) base URL for ComfyUI."""
        return f"{self.scheme}://{self.host}:{self.port}"

    @property
    def ws_scheme(self) -> str:
        """Return the WebSocket scheme matching the HTTP scheme."""
        return "wss" if self.scheme == "https" else "ws"

    def ws_url(self, client_id: str) -> str:
        """Return the WebSocket URL for progress tracking."""
        query = urllib.parse.urlencode({"clientId": client_id})
        return f"{self.ws_scheme}://{self.host}:{self.port}/ws?{query}"

    @classmethod
    def from_env(
        cls,
        *,
        host: str | None = None,
        port: int | None = None,
        timeout: float | None = None,
    ) -> ComfyUIConfig:
        """Build config from CLI overrides and COMFYUI_URL / COMFYUI_HOST / COMFYUI_PORT env vars."""
        scheme = "http"
        resolved_host = os.environ.get("COMFYUI_HOST", "127.0.0.1")
        resolved_port = int(os.environ.get("COMFYUI_PORT", "8188"))

        url_env = os.environ.get("COMFYUI_URL", "").strip()
        if url_env:
            parsed = urllib.parse.urlparse(url_env)
            if parsed.scheme in {"http", "https"}:
                scheme = parsed.scheme
            if parsed.hostname:
                resolved_host = parsed.hostname
            if parsed.port is not None:
                resolved_port = parsed.port

        if host is not None:
            resolved_host = host
        if port is not None:
            resolved_port = port

        resolved_timeout = timeout if timeout is not None else float(os.environ.get("COMFYUI_TIMEOUT", "300"))
        return cls(host=resolved_host, port=resolved_port, scheme=scheme, timeout=resolved_timeout)


@dataclass(frozen=True)
class GeneratedImage:
    """An image downloaded from ComfyUI's /view endpoint."""

    filename: str
    subfolder: str
    image_type: str
    data: bytes


class ComfyUIClient:
    """Client for submitting ComfyUI workflows, tracking progress, and downloading outputs."""

    def __init__(
        self,
        config: ComfyUIConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or ComfyUIConfig.from_env()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(base_url=self.config.base_url, timeout=30.0)

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> ComfyUIClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _unreachable_error(self, cause: Exception) -> ComfyUIConnectionError:
        """Format a clear, actionable error when ComfyUI is unreachable."""
        return ComfyUIConnectionError(
            f"Cannot reach ComfyUI at {self.config.base_url} ({cause}). "
            "Make sure ComfyUI is running locally (e.g. `python main.py --listen 127.0.0.1 --port 8188`) "
            "or set COMFYUI_HOST / COMFYUI_PORT (or --host / --port)."
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Execute an HTTP request and translate connection errors."""
        try:
            response = self._http.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError) as exc:
            raise self._unreachable_error(exc) from exc
        except httpx.TimeoutException as exc:
            raise ComfyUITimeoutError(f"Request {method} {path} to {self.config.base_url} timed out: {exc}") from exc
        return response

    def health_check(self) -> dict[str, Any]:
        """Verify ComfyUI is reachable via GET /system_stats."""
        response = self._request("GET", "/system_stats")
        if response.status_code >= 400:
            raise ComfyUIExecutionError(f"ComfyUI health check failed (HTTP {response.status_code}): {response.text}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise ComfyUIExecutionError("Unexpected /system_stats response from ComfyUI.")
        return payload

    def upload_image(self, image_path: str | Path, *, overwrite: bool = True, subfolder: str = "") -> str:
        """Upload a local image to ComfyUI via POST /upload/image and return its server filename."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input image not found: '{path}'")

        data: dict[str, str] = {"overwrite": "true" if overwrite else "false"}
        if subfolder:
            data["subfolder"] = subfolder

        with path.open("rb") as fh:
            files = {"image": (path.name, fh, "application/octet-stream")}
            response = self._request("POST", "/upload/image", files=files, data=data)

        if response.status_code >= 400:
            raise ComfyUIExecutionError(f"Failed to upload '{path}' (HTTP {response.status_code}): {response.text}")

        body = response.json()
        name = str(body.get("name", path.name))
        uploaded_sub = str(body.get("subfolder", ""))
        return f"{uploaded_sub}/{name}" if uploaded_sub else name

    def submit_prompt(self, workflow: Mapping[str, Any], *, client_id: str | None = None) -> str:
        """Submit a workflow JSON graph via POST /prompt and return its prompt_id."""
        payload: dict[str, Any] = {"prompt": dict(workflow)}
        if client_id:
            payload["client_id"] = client_id

        response = self._request("POST", "/prompt", json=payload)
        if response.status_code >= 400:
            raise ComfyUIExecutionError(f"ComfyUI rejected workflow (HTTP {response.status_code}): {response.text}")

        body = response.json()
        node_errors = body.get("node_errors")
        if node_errors:
            raise ComfyUIExecutionError(f"ComfyUI workflow validation failed: {json.dumps(node_errors)}")

        prompt_id = body.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUIExecutionError(f"ComfyUI did not return a prompt_id: {body}")
        return prompt_id

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        """Fetch a single prompt's history entry via GET /history/{prompt_id}, or None if pending."""
        response = self._request("GET", f"/history/{prompt_id}")
        if response.status_code >= 400:
            raise ComfyUIExecutionError(
                f"Failed to query /history/{prompt_id} (HTTP {response.status_code}): {response.text}"
            )
        body = response.json()
        if isinstance(body, dict) and prompt_id in body and isinstance(body[prompt_id], dict):
            entry: dict[str, Any] = body[prompt_id]
            return entry
        return None

    def poll_history(self, prompt_id: str, *, deadline: float | None = None) -> dict[str, Any]:
        """Poll GET /history/{prompt_id} until the prompt completes or times out."""
        end_time = deadline if deadline is not None else time.monotonic() + self.config.timeout
        while True:
            entry = self.get_history(prompt_id)
            if entry is not None:
                _raise_if_history_errored(prompt_id, entry)
                return entry
            if time.monotonic() >= end_time:
                raise ComfyUITimeoutError(
                    f"Timed out after {self.config.timeout:.0f}s waiting for ComfyUI prompt '{prompt_id}'."
                )
            time.sleep(self.config.poll_interval)

    def _track_websocket(
        self,
        prompt_id: str,
        client_id: str,
        deadline: float,
        on_progress: ProgressCallback | None,
    ) -> None:
        """Listen to ComfyUI WebSocket events until prompt finishes or connection drops."""
        ws_url = self.config.ws_url(client_id)
        try:
            ws = websocket.create_connection(ws_url, timeout=min(10.0, max(1.0, deadline - time.monotonic())))
        except (OSError, websocket.WebSocketException):
            return

        try:
            while time.monotonic() < deadline:
                ws.settimeout(min(5.0, max(0.5, deadline - time.monotonic())))
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    if self.get_history(prompt_id) is not None:
                        return
                    continue
                except (OSError, websocket.WebSocketException):
                    return

                if not isinstance(raw, str):
                    continue
                if _handle_ws_message(raw, prompt_id, on_progress):
                    return
        finally:
            ws.close()

    def wait_for_prompt(
        self,
        prompt_id: str,
        *,
        client_id: str,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Track prompt execution over WebSocket, then confirm outputs via /history."""
        deadline = time.monotonic() + self.config.timeout
        self._track_websocket(prompt_id, client_id, deadline, on_progress)
        return self.poll_history(prompt_id, deadline=deadline)

    def download_image(self, filename: str, *, subfolder: str = "", image_type: str = "output") -> bytes:
        """Download a generated image from ComfyUI via GET /view."""
        params = {"filename": filename, "subfolder": subfolder, "type": image_type}
        response = self._request("GET", "/view", params=params)
        if response.status_code >= 400:
            raise ComfyUIExecutionError(
                f"Failed to download image '{filename}' (HTTP {response.status_code}): {response.text}"
            )
        return response.content

    def run_workflow(
        self,
        workflow: Mapping[str, Any],
        *,
        on_progress: ProgressCallback | None = None,
    ) -> list[GeneratedImage]:
        """Submit a workflow, wait for completion, and download all generated output images."""
        client_id = str(uuid.uuid4())
        prompt_id = self.submit_prompt(workflow, client_id=client_id)
        history = self.wait_for_prompt(prompt_id, client_id=client_id, on_progress=on_progress)
        return self._collect_images(prompt_id, history)

    def _collect_images(self, prompt_id: str, history: Mapping[str, Any]) -> list[GeneratedImage]:
        """Extract and download all images listed in a prompt's /history outputs."""
        outputs = history.get("outputs", {})
        if not isinstance(outputs, dict):
            return []

        images: list[GeneratedImage] = []
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for img_meta in node_output.get("images", []):
                if not isinstance(img_meta, dict) or "filename" not in img_meta:
                    continue
                filename = str(img_meta["filename"])
                subfolder = str(img_meta.get("subfolder", ""))
                image_type = str(img_meta.get("type", "output"))
                raw_bytes = self.download_image(filename, subfolder=subfolder, image_type=image_type)
                images.append(
                    GeneratedImage(
                        filename=filename,
                        subfolder=subfolder,
                        image_type=image_type,
                        data=raw_bytes,
                    )
                )

        if not images:
            raise ComfyUIExecutionError(f"Prompt '{prompt_id}' finished in ComfyUI but produced no output images.")
        return images


def _handle_ws_message(raw: str, prompt_id: str, on_progress: ProgressCallback | None) -> bool:
    """Process one JSON WebSocket message. Return True if the prompt finished."""
    try:
        message = json.loads(raw)
    except json.JSONDecodeError:
        return False

    msg_type = message.get("type")
    data = message.get("data", {})
    if not isinstance(data, dict):
        return False

    msg_prompt_id = data.get("prompt_id")
    if msg_prompt_id is not None and msg_prompt_id != prompt_id:
        return False

    if msg_type == "progress" and on_progress is not None:
        step = int(data.get("value", 0))
        total = int(data.get("max", 0))
        node = str(data["node"]) if data.get("node") is not None else None
        on_progress(step, total, node)
    elif msg_type == "execution_error":
        detail = data.get("exception_message") or json.dumps(data)
        raise ComfyUIExecutionError(f"ComfyUI execution failed for prompt '{prompt_id}': {detail}")
    elif msg_type == "executing" and data.get("node") is None and msg_prompt_id == prompt_id:
        return True
    return False


def _raise_if_history_errored(prompt_id: str, entry: Mapping[str, Any]) -> None:
    """Raise ComfyUIExecutionError if the history status indicates an error."""
    status = entry.get("status")
    if not isinstance(status, dict):
        return
    if status.get("status_str") == "error":
        messages = status.get("messages", [])
        raise ComfyUIExecutionError(f"ComfyUI prompt '{prompt_id}' failed: {messages}")


def _parse_kv_params(items: list[str]) -> dict[str, Any]:
    """Parse KEY=VALUE CLI arguments, coercing ints and floats where appropriate."""
    params: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --param, got '{item}'")
        key, raw_val = item.split("=", 1)
        params[key.strip()] = _coerce_scalar(raw_val.strip())
    return params


def _coerce_scalar(raw: str) -> Any:
    """Coerce numeric CLI strings to int/float while leaving plain strings intact."""
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for comfy_client."""
    parser = argparse.ArgumentParser(description="ComfyUI API client for comic-gen.")
    parser.add_argument("--host", default=None, help="ComfyUI host (default: COMFYUI_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="ComfyUI port (default: COMFYUI_PORT or 8188)")
    parser.add_argument("--timeout", type=float, default=None, help="Prompt timeout in seconds (default: 300)")
    parser.add_argument("--check", action="store_true", help="Check whether ComfyUI is reachable and exit")
    parser.add_argument("--workflow", help="Workflow template name or path to JSON file")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Workflow placeholder override (repeatable)",
    )
    parser.add_argument("--output", "-o", default="output", help="Directory to save downloaded images")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for checking ComfyUI or running a single workflow."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = ComfyUIConfig.from_env(host=args.host, port=args.port, timeout=args.timeout)

    try:
        with ComfyUIClient(config) as client:
            if args.check:
                stats = client.health_check()
                devices = stats.get("devices", [])
                gpu = devices[0].get("name", "unknown") if devices else "none"
                print(f"ComfyUI reachable at {config.base_url} (device: {gpu})")
                return 0

            if not args.workflow:
                parser.error("Provide --check or --workflow <template>.")

            template = load_workflow_template(args.workflow)
            workflow = render_workflow(template, _parse_kv_params(args.param))
            images = client.run_workflow(
                workflow,
                on_progress=lambda step, total, node: print(f"  step {step}/{total} (node {node})", file=sys.stderr),
            )
            out_dir = Path(args.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            for img in images:
                dest = out_dir / img.filename
                dest.write_bytes(img.data)
                print(dest)
            return 0
    except (ComfyUIError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
