import io
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from PIL import Image

import comfy_client
from comfy_client import (
    ComfyUIClient,
    ComfyUIConfig,
    ComfyUIConnectionError,
    ComfyUIExecutionError,
    ComfyUITimeoutError,
)


def _png_bytes(color: str = "#336699") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_config_from_env_and_overrides(monkeypatch):
    monkeypatch.setenv("COMFYUI_HOST", "10.0.0.5")
    monkeypatch.setenv("COMFYUI_PORT", "9000")
    monkeypatch.delenv("COMFYUI_URL", raising=False)
    cfg = ComfyUIConfig.from_env()
    assert cfg.base_url == "http://10.0.0.5:9000"
    assert cfg.ws_url("abc") == "ws://10.0.0.5:9000/ws?clientId=abc"

    monkeypatch.setenv("COMFYUI_URL", "https://gpu.local:8443")
    cfg_https = ComfyUIConfig.from_env(host="override.local", port=7777, timeout=60.0)
    assert cfg_https.base_url == "https://override.local:7777"
    assert cfg_https.ws_scheme == "wss"
    assert cfg_https.timeout == 60.0


def test_unreachable_comfyui_raises_clear_error():
    def _fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(_fail)
    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=transport)
    client = ComfyUIClient(ComfyUIConfig(), http_client=http)

    with pytest.raises(ComfyUIConnectionError) as exc_info:
        client.health_check()

    msg = str(exc_info.value)
    assert "http://127.0.0.1:8188" in msg
    assert "COMFYUI_HOST" in msg


def test_timeout_translates_to_comfyui_timeout():
    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_timeout))
    client = ComfyUIClient(ComfyUIConfig(), http_client=http)
    with pytest.raises(ComfyUITimeoutError):
        client.health_check()


def test_run_workflow_end_to_end_with_websocket_progress():
    png = _png_bytes()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p-123", "node_errors": {}})
        if request.url.path == "/history/p-123":
            return httpx.Response(
                200,
                json={
                    "p-123": {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "13": {"images": [{"filename": "panel_01.png", "subfolder": "", "type": "output"}]}
                        },
                    }
                },
            )
        if request.url.path == "/view":
            assert request.url.params["filename"] == "panel_01.png"
            return httpx.Response(200, content=png)
        return httpx.Response(404)

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_handler))
    client = ComfyUIClient(ComfyUIConfig(poll_interval=0.01), http_client=http)

    fake_ws = MagicMock()
    fake_ws.recv.side_effect = [
        json.dumps({"type": "progress", "data": {"prompt_id": "p-123", "value": 1, "max": 2, "node": "11"}}),
        json.dumps({"type": "progress", "data": {"prompt_id": "other", "value": 9, "max": 10, "node": "11"}}),
        json.dumps({"type": "executing", "data": {"prompt_id": "p-123", "node": None}}),
    ]

    progress_events: list[tuple[int, int, str | None]] = []
    with patch("comfy_client.websocket.create_connection", return_value=fake_ws):
        images = client.run_workflow({"1": {}}, on_progress=lambda s, t, n: progress_events.append((s, t, n)))

    assert progress_events == [(1, 2, "11")]
    assert len(images) == 1
    assert images[0].filename == "panel_01.png"
    assert images[0].data == png


def test_submit_prompt_node_errors_and_ws_execution_error():
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p-err", "node_errors": {"1": "missing checkpoint"}})
        return httpx.Response(404)

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_handler))
    client = ComfyUIClient(ComfyUIConfig(), http_client=http)
    with pytest.raises(ComfyUIExecutionError, match="missing checkpoint"):
        client.submit_prompt({"1": {}})

    with pytest.raises(ComfyUIExecutionError, match="OOM"):
        comfy_client._handle_ws_message(
            json.dumps({"type": "execution_error", "data": {"prompt_id": "p-1", "exception_message": "OOM"}}),
            "p-1",
            None,
        )


def test_upload_image_and_missing_file(tmp_path):
    img_path = tmp_path / "ref.png"
    img_path.write_bytes(_png_bytes())

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/upload/image"
        return httpx.Response(200, json={"name": "ref.png", "subfolder": "refs"})

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_handler))
    client = ComfyUIClient(ComfyUIConfig(), http_client=http)
    assert client.upload_image(img_path, subfolder="refs") == "refs/ref.png"

    with pytest.raises(FileNotFoundError):
        client.upload_image(tmp_path / "missing.png")


def test_poll_history_timeout_and_error_status():
    def _pending(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_pending))
    client = ComfyUIClient(ComfyUIConfig(timeout=0.05, poll_interval=0.01), http_client=http)
    with pytest.raises(ComfyUITimeoutError):
        client.poll_history("p-never")

    def _errored(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"p-bad": {"status": {"status_str": "error", "messages": ["boom"]}}})

    http_err = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(_errored))
    client_err = ComfyUIClient(ComfyUIConfig(), http_client=http_err)
    with pytest.raises(ComfyUIExecutionError, match="boom"):
        client_err.poll_history("p-bad")


def test_cli_check_and_workflow(tmp_path, capsys):
    png = _png_bytes()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"devices": [{"name": "NVIDIA RTX 4090"}]})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p-cli"})
        if request.url.path == "/history/p-cli":
            return httpx.Response(
                200,
                json={"p-cli": {"outputs": {"13": {"images": [{"filename": "out.png"}]}}}},
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=png)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_client_cls = httpx.Client

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client_cls(*args, **kwargs)

    with patch("comfy_client.httpx.Client", side_effect=_mock_client):
        assert comfy_client.main(["--check"]) == 0
        assert "RTX 4090" in capsys.readouterr().out

        with patch("comfy_client.websocket.create_connection", side_effect=OSError("no ws")):
            rc = comfy_client.main(
                ["--workflow", "txt2img_panel", "--param", "SEED=7", "--param", "CFG=5.5", "-o", str(tmp_path)]
            )
        assert rc == 0
        assert (tmp_path / "out.png").is_file()
