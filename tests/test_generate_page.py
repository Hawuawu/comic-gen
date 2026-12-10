import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import generate_page
from comfy_client import ComfyUIConnectionError, GeneratedImage
from comic_gen.models import PageSpec


def _png_bytes(color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_build_panel_workflow_selects_controlnet_or_txt2img():
    example = Path(__file__).resolve().parent.parent / "page_spec.example.json"
    spec = PageSpec.from_json_file(example)

    wf_txt = generate_page.build_panel_workflow(spec.panels[0], page=spec)
    assert "14" not in wf_txt
    assert "masterpiece" in wf_txt["4"]["inputs"]["text"]

    wf_cn = generate_page.build_panel_workflow(spec.panels[2], page=spec)
    assert "14" in wf_cn
    assert wf_cn["15"]["inputs"]["image"] == "pose_running_openpose.png"
    assert wf_cn["2"]["inputs"]["lora_name"] == "comic_ink_xl.safetensors"


def test_generate_comic_page_writes_panel_and_page_pngs(tmp_path):
    ref_img = tmp_path / "akira.png"
    ref_img.write_bytes(_png_bytes("#999999"))

    spec = PageSpec.from_dict(
        {
            "title": "Test Page",
            "style_tags": ["masterpiece"],
            "layout": {"columns": 2, "page_width": 600, "page_height": 400},
            "panels": [
                {
                    "id": "p1",
                    "tags": ["1girl"],
                    "character_ref": {"image": "akira.png", "weight": 0.6},
                    "dialogue": [{"type": "caption", "text": "Panel 1"}],
                },
                {
                    "id": "p2",
                    "tags": ["1boy"],
                    "dialogue": [{"type": "speech", "speaker": "Ren", "text": "Hi!", "position": "bottom-right"}],
                },
            ],
        }
    )

    mock_client = MagicMock()
    mock_client.upload_image.return_value = "uploaded_akira.png"
    mock_client.run_workflow.side_effect = [
        [GeneratedImage("p1.png", "", "output", _png_bytes("#CC4444"))],
        [GeneratedImage("p2.png", "", "output", _png_bytes("#4444CC"))],
    ]

    out_dir = tmp_path / "out"
    result = generate_page.generate_comic_page(spec, client=mock_client, output_dir=out_dir, base_dir=tmp_path)

    assert result.page_path == out_dir / "page.png"
    assert result.page_path.is_file()
    assert len(result.panel_paths) == 2
    assert all(p.is_file() for p in result.panel_paths)
    mock_client.upload_image.assert_called_once_with(ref_img)


def test_cli_dry_run_and_unreachable_error(tmp_path, capsys):
    example = Path(__file__).resolve().parent.parent / "page_spec.example.json"
    assert generate_page.main([str(example), "--dry-run"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert set(parsed.keys()) == {"panel_01", "panel_02", "panel_03", "panel_04"}

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.health_check.side_effect = ComfyUIConnectionError("Cannot reach ComfyUI at http://127.0.0.1:8188")

    with patch("generate_page.ComfyUIClient", return_value=mock_client):
        rc = generate_page.main([str(example), "-o", str(tmp_path / "out")])
    assert rc == 1
    assert "Cannot reach ComfyUI" in capsys.readouterr().err
