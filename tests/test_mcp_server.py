import asyncio
import io
import json
from unittest.mock import MagicMock

from PIL import Image

import mcp_server
from comfy_client import ComfyUIConnectionError, GeneratedImage


def _png_bytes(color: str = "#4477AA") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _mock_client_factory(side_effects: list[object]):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.run_workflow.side_effect = side_effects
    return lambda: mock_client


def test_mcp_server_registers_both_tools(tmp_path):
    server = mcp_server.create_server(default_output_dir=tmp_path)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"generate_panel", "generate_page"}


def test_mcp_generate_panel_tool_success_and_dialogue(tmp_path):
    factory = _mock_client_factory([[GeneratedImage("p1.png", "", "output", _png_bytes())]])
    server = mcp_server.create_server(client_factory=factory, default_output_dir=tmp_path)

    spec = {
        "id": "hero_shot",
        "tags": ["1girl", "rooftop"],
        "shot": "wide shot",
        "seed": 99,
        "dialogue": [{"type": "speech", "speaker": "Akira", "text": "Ready.", "position": "top-left"}],
    }
    raw_result = asyncio.run(server.call_tool("generate_panel", {"spec": spec}))
    content = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    payload = json.loads(content[0].text)

    assert payload["ok"] is True
    assert payload["panel_id"] == "hero_shot"
    assert payload["seed"] == 99
    assert (tmp_path / "hero_shot.png").is_file()


def test_mcp_generate_page_tool_success(tmp_path):
    factory = _mock_client_factory(
        [
            [GeneratedImage("p1.png", "", "output", _png_bytes("#AA4444"))],
            [GeneratedImage("p2.png", "", "output", _png_bytes("#44AA44"))],
        ]
    )
    server = mcp_server.create_server(client_factory=factory, default_output_dir=tmp_path)

    spec = {
        "title": "MCP Page",
        "layout": {"columns": 2, "page_width": 600, "page_height": 400},
        "panels": [
            {"id": "p1", "tags": ["1girl"]},
            {"id": "p2", "tags": ["1boy"]},
        ],
    }
    raw_result = asyncio.run(server.call_tool("generate_page", {"spec": spec, "output_dir": str(tmp_path / "pg")}))
    content = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    payload = json.loads(content[0].text)

    assert payload["ok"] is True
    assert payload["panel_count"] == 2
    assert (tmp_path / "pg" / "page.png").is_file()


def test_mcp_tools_return_structured_error_when_comfyui_unreachable(tmp_path):
    factory = _mock_client_factory([ComfyUIConnectionError("Cannot reach ComfyUI at http://127.0.0.1:8188")])
    server = mcp_server.create_server(client_factory=factory, default_output_dir=tmp_path)

    raw_result = asyncio.run(server.call_tool("generate_panel", {"spec": {"tags": ["1girl"]}}))
    content = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    payload = json.loads(content[0].text)

    assert payload["ok"] is False
    assert "Cannot reach ComfyUI" in payload["error"]
