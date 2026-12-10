import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

import generate_page
from comfy_client import GeneratedImage
from comic_gen.inpaint import build_inpaint_input, build_mask
from comic_gen.models import InpaintSpec, PageSpec, PanelSpec


def _png_bytes(color: str, size: tuple[int, int] = (200, 100)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


# --- spec parsing -----------------------------------------------------------------------------


def test_inpaint_spec_parses_region_and_defaults():
    step = InpaintSpec.from_dict({"tags": "cat slippers, fluffy", "region": [0.1, 0.5, 0.6, 1.0]})
    assert step.tags == ("cat slippers", "fluffy")
    assert step.region == (0.1, 0.5, 0.6, 1.0)
    assert step.mask is None
    assert (step.denoise, step.grow, step.seed) == (0.85, 24, None)
    assert step.build_prompt(("masterpiece",)) == "masterpiece, cat slippers, fluffy"


def test_panel_spec_collects_inpaint_passes():
    panel = PanelSpec.from_dict(
        {
            "id": "p4",
            "tags": ["panther"],
            "inpaint": [
                {"tags": ["slippers"], "region": [0, 0.7, 0.5, 1], "denoise": 0.9, "grow": 8, "seed": 7},
                {"tags": ["anger vein"], "mask": "masks/p4_head.png"},
            ],
        }
    )
    assert len(panel.inpaint) == 2
    assert panel.inpaint[0].seed == 7
    assert panel.inpaint[1].mask == "masks/p4_head.png"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"region": [0, 0, 1, 1]}, "'tags' must describe"),
        ({"tags": ["x"]}, "exactly one of 'region' or 'mask'"),
        ({"tags": ["x"], "region": [0, 0, 1, 1], "mask": "m.png"}, "exactly one of 'region' or 'mask'"),
        ({"tags": ["x"], "region": [0, 0, 1]}, "must be [x0, y0, x1, y1]"),
        ({"tags": ["x"], "region": [0.5, 0, 0.2, 1]}, "0 <= x0 < x1 <= 1"),
        ({"tags": ["x"], "region": [0, 0, 1, 1.5]}, "0 <= x0 < x1 <= 1"),
        ({"tags": ["x"], "region": [0, 0, 1, 1], "denoise": 0}, "'denoise' must be in (0, 1]"),
        ({"tags": ["x"], "region": [0, 0, 1, 1], "grow": -1}, "'grow' must be >= 0"),
        ({"tags": 5, "region": [0, 0, 1, 1]}, "'tags' must be a list"),
    ],
)
def test_inpaint_spec_validation_errors(raw, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace("[", r"\[")):
        InpaintSpec.from_dict(raw)


def test_panel_inpaint_must_be_a_list():
    with pytest.raises(ValueError, match="'inpaint' must be a list"):
        PanelSpec.from_dict({"id": "p", "tags": ["x"], "inpaint": {"tags": ["y"], "region": [0, 0, 1, 1]}})


# --- masks ------------------------------------------------------------------------------------


def test_region_mask_covers_exactly_the_fractional_box():
    step = InpaintSpec(tags=("x",), region=(0.25, 0.5, 0.75, 1.0))
    mask = build_mask(step, (200, 100))
    assert mask.mode == "L"
    assert mask.getpixel((50, 50)) == 255  # top-left corner of box
    assert mask.getpixel((149, 99)) == 255  # bottom-right corner of box
    assert mask.getpixel((49, 50)) == 0
    assert mask.getpixel((150, 99)) == 0
    assert mask.getpixel((100, 49)) == 0


def test_file_mask_is_resolved_relative_to_base_dir_resized_and_thresholded(tmp_path):
    (tmp_path / "masks").mkdir()
    src = Image.new("L", (20, 10), 0)
    src.paste(200, (0, 0, 10, 10))  # left half "white-ish"
    src.save(tmp_path / "masks" / "m.png")

    mask = build_mask(InpaintSpec(tags=("x",), mask="masks/m.png"), (200, 100), base_dir=tmp_path)
    assert mask.size == (200, 100)
    assert mask.getpixel((10, 50)) == 255
    assert mask.getpixel((190, 50)) == 0


def test_missing_file_mask_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Inpaint mask not found"):
        build_mask(InpaintSpec(tags=("x",), mask="nope.png"), (10, 10), base_dir=tmp_path)


def test_inpaint_input_makes_masked_pixels_transparent_and_keeps_rgb():
    image = Image.new("RGB", (4, 2), "#336699")
    mask = Image.new("L", (4, 2), 0)
    mask.putpixel((1, 1), 255)
    rgba = build_inpaint_input(image, mask)
    assert rgba.mode == "RGBA"
    assert rgba.getpixel((1, 1)) == (0x33, 0x66, 0x99, 0)  # repaint here, RGB preserved
    assert rgba.getpixel((0, 0)) == (0x33, 0x66, 0x99, 255)


def test_inpaint_input_rejects_mismatched_mask():
    with pytest.raises(ValueError, match="does not match"):
        build_inpaint_input(Image.new("RGB", (4, 4)), Image.new("L", (2, 2)))


# --- workflow + generation --------------------------------------------------------------------


def _spec_with_inpaint(**panel_extra):
    return PageSpec.from_dict(
        {
            "checkpoint": "janku.safetensors",
            "negative_prompt": "lowres",
            "style_tags": ["masterpiece"],
            "layout": {"columns": 1, "page_width": 400, "page_height": 300},
            "panels": [
                {
                    "id": "p1",
                    "tags": ["panther"],
                    "seed": 100,
                    "width": 200,
                    "height": 100,
                    "inpaint": [{"tags": ["cat slippers"], "region": [0, 0.5, 1, 1], "denoise": 0.9, "grow": 12}],
                    **panel_extra,
                }
            ],
        }
    )


def test_build_inpaint_workflow_fills_region_prompt_and_prunes_unused_lora():
    spec = _spec_with_inpaint()
    panel = spec.panels[0]
    wf = generate_page.build_inpaint_workflow(panel, panel.inpaint[0], page=spec, inpaint_image="up.png", index=0)

    assert wf["4"]["inputs"]["text"] == "masterpiece, cat slippers"
    assert wf["5"]["inputs"]["text"] == "lowres"
    assert wf["1"]["inputs"]["ckpt_name"] == "janku.safetensors"
    assert wf["6"]["inputs"]["image"] == "up.png"
    assert wf["7"]["inputs"]["expand"] == 12
    assert wf["11"]["inputs"]["denoise"] == 0.9
    assert wf["11"]["inputs"]["seed"] == 1100  # panel seed + 1000 + index when no seed given
    assert wf["13"]["inputs"]["filename_prefix"] == "p1_inpaint1"
    assert "2" not in wf  # no LoRA -> LoraLoader pruned
    assert wf["11"]["inputs"]["model"] == ["1", 0]


def test_build_inpaint_workflow_keeps_panel_lora_and_explicit_seed():
    spec = _spec_with_inpaint(lora={"name": "worgen.safetensors", "strength": 0.6})
    panel = spec.panels[0]
    step = InpaintSpec(tags=("x",), region=(0, 0, 1, 1), seed=5)
    wf = generate_page.build_inpaint_workflow(panel, step, page=spec, inpaint_image="up.png", index=3)
    assert wf["2"]["inputs"]["lora_name"] == "worgen.safetensors"
    assert wf["11"]["inputs"]["seed"] == 5


def test_generate_panel_runs_inpaint_pass_and_keeps_base(tmp_path):
    spec = _spec_with_inpaint()
    panel = spec.panels[0]

    uploads: list[Image.Image] = []

    def _capture_upload(path):
        with Image.open(path) as im:
            uploads.append(im.copy())
        return "uploaded_mask.png"

    client = MagicMock()
    client.upload_image.side_effect = _capture_upload
    client.run_workflow.side_effect = [
        [GeneratedImage("base.png", "", "output", _png_bytes("#CC0000"))],
        [GeneratedImage("fixed.png", "", "output", _png_bytes("#00CC00"))],
    ]

    out = tmp_path / "p1.png"
    image = generate_page.generate_panel(panel, client=client, output_path=out, page=spec)

    assert image.getpixel((0, 0)) == (0, 0xCC, 0)  # final = inpainted result
    with Image.open(tmp_path / "p1_base.png") as base:
        assert base.convert("RGB").getpixel((0, 0)) == (0xCC, 0, 0)

    # Uploaded input: top half opaque, bottom half (the region) transparent.
    (sent,) = uploads
    assert sent.mode == "RGBA"
    assert sent.getpixel((100, 10))[3] == 255
    assert sent.getpixel((100, 90))[3] == 0

    inpaint_wf = client.run_workflow.call_args_list[1].args[0]
    assert inpaint_wf["6"]["inputs"]["image"] == "uploaded_mask.png"


def test_dry_run_lists_inpaint_workflows(tmp_path, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "panels": [
                    {"id": "p1", "tags": ["a"], "inpaint": [{"tags": ["b"], "region": [0, 0, 1, 1]}]},
                    {"id": "p2", "tags": ["c"]},
                ]
            }
        )
    )
    assert generate_page.main([str(spec_file), "--dry-run"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert set(parsed) == {"p1", "p1:inpaint1", "p2"}
    assert parsed["p1:inpaint1"]["6"]["inputs"]["image"] == "<panel with mask>"


def test_inpaint_template_is_valid_json_with_expected_nodes():
    path = Path(__file__).resolve().parent.parent / "workflows" / "inpaint_panel.json"
    wf = json.loads(path.read_text())
    classes = {n["class_type"] for n in wf.values()}
    assert {"LoadImage", "GrowMask", "InpaintModelConditioning", "ImageCompositeMasked", "SaveImage"} <= classes
