import pytest

from comic_gen.workflow import load_workflow_template, render_workflow, resolve_workflow_path


def test_load_bundled_templates():
    txt2img = load_workflow_template("txt2img_panel")
    controlnet = load_workflow_template("controlnet_panel")
    assert txt2img["1"]["class_type"] == "CheckpointLoaderSimple"
    assert "14" in controlnet
    assert controlnet["16"]["class_type"] == "ControlNetApplyAdvanced"


def test_resolve_missing_template_raises():
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        resolve_workflow_path("does_not_exist")


def test_render_txt2img_prunes_disabled_lora_and_ipadapter():
    template = load_workflow_template("txt2img_panel")
    rendered = render_workflow(
        template,
        {
            "PROMPT": "1girl, rooftop",
            "SEED": 1234,
            "WIDTH": 1024,
            "HEIGHT": 1024,
        },
    )
    assert "2" not in rendered  # LoraLoader bypassed
    assert "7" not in rendered  # IPAdapterModelLoader removed
    assert "8" not in rendered  # CLIPVisionLoader removed
    assert "9" not in rendered  # LoadImage removed
    assert "10" not in rendered  # IPAdapterAdvanced removed
    assert rendered["3"]["inputs"]["clip"] == ["1", 1]
    assert rendered["11"]["inputs"]["model"] == ["1", 0]
    assert rendered["11"]["inputs"]["seed"] == 1234
    assert rendered["6"]["inputs"]["width"] == 1024


def test_render_txt2img_keeps_enabled_lora_and_ipadapter():
    template = load_workflow_template("txt2img_panel")
    rendered = render_workflow(
        template,
        {
            "PROMPT": "1girl, rooftop",
            "LORA_NAME": "comic_ink.safetensors",
            "LORA_STRENGTH": 0.7,
            "IPADAPTER_IMAGE": "akira_ref.png",
            "IPADAPTER_WEIGHT": 0.6,
        },
    )
    assert "2" in rendered
    assert rendered["2"]["inputs"]["lora_name"] == "comic_ink.safetensors"
    assert rendered["2"]["inputs"]["strength_model"] == 0.7
    assert "10" in rendered
    assert rendered["9"]["inputs"]["image"] == "akira_ref.png"
    assert rendered["10"]["inputs"]["weight"] == 0.6
    assert rendered["11"]["inputs"]["model"] == ["10", 0]


def test_render_controlnet_preserves_controlnet_nodes():
    template = load_workflow_template("controlnet_panel")
    rendered = render_workflow(
        template,
        {
            "PROMPT": "1boy, running",
            "CONTROLNET_IMAGE": "pose.png",
            "CONTROLNET_STRENGTH": 0.8,
        },
    )
    assert rendered["15"]["inputs"]["image"] == "pose.png"
    assert rendered["16"]["inputs"]["strength"] == 0.8
    assert rendered["11"]["inputs"]["positive"] == ["16", 0]


def test_render_inline_token_and_missing_token_error():
    template = {"1": {"inputs": {"prefix": "page_{{CUSTOM_TAG}}_out"}}}
    rendered = render_workflow(template, {"CUSTOM_TAG": "01"}, prune_optional=False)
    assert rendered["1"]["inputs"]["prefix"] == "page_01_out"

    with pytest.raises(ValueError, match="UNKNOWN_KEY"):
        render_workflow({"1": {"inputs": {"x": "{{UNKNOWN_KEY}}"}}}, {}, prune_optional=False)

    with pytest.raises(ValueError, match="UNKNOWN_INLINE"):
        render_workflow({"1": {"inputs": {"x": "pre_{{UNKNOWN_INLINE}}"}}}, {}, prune_optional=False)


def test_load_invalid_workflow_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_workflow_template(bad)
