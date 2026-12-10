from pathlib import Path

import pytest

from comic_gen.models import DialogueItem, LayoutSpec, PageSpec, PanelSpec


def test_parse_example_page_spec():
    example = Path(__file__).resolve().parent.parent / "page_spec.example.json"
    spec = PageSpec.from_json_file(example)
    assert spec.title.startswith("Rain Over Neo-Kowloon")
    assert len(spec.panels) == 4
    assert spec.panels[1].character_ref is not None
    assert spec.panels[2].controlnet is not None
    assert spec.panels[2].lora is not None
    assert spec.layout.resolve_rows(len(spec.panels)) == [[0], [1, 2], [3]]


def test_panel_build_prompt_combines_style_tags_and_shot():
    panel = PanelSpec.from_dict({"tags": "1girl, rooftop", "shot": "wide shot"})
    prompt = panel.build_prompt(("masterpiece", "best quality"))
    assert prompt == "masterpiece, best quality, 1girl, rooftop, wide shot"


def test_validation_errors():
    with pytest.raises(ValueError, match="non-empty"):
        DialogueItem.from_dict({"text": "   "})

    with pytest.raises(ValueError, match="invalid type"):
        DialogueItem.from_dict({"text": "Hi", "type": "whisper"})

    with pytest.raises(ValueError, match="invalid position"):
        DialogueItem.from_dict({"text": "Hi", "position": "middle"})

    with pytest.raises(ValueError, match="tags"):
        PanelSpec.from_dict({"tags": [], "shot": ""})

    with pytest.raises(ValueError, match="width and height"):
        PanelSpec.from_dict({"tags": ["1girl"], "width": 32, "height": 32})

    with pytest.raises(ValueError, match="non-empty 'panels'"):
        PageSpec.from_dict({"panels": []})

    with pytest.raises(ValueError, match="panel index 5"):
        LayoutSpec.from_dict({"rows": [[0, 5]]}).resolve_rows(2)


def test_layout_auto_chunks_by_columns():
    layout = LayoutSpec(columns=2)
    assert layout.resolve_rows(5) == [[0, 1], [2, 3], [4]]
