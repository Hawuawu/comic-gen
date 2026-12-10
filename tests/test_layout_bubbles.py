import pytest
from PIL import Image, ImageDraw, ImageFont

from comic_gen.bubbles import _measure_lines, load_font, render_dialogue
from comic_gen.layout import assemble_page, compute_panel_rects
from comic_gen.models import DialogueItem, LayoutSpec, PanelSpec


def test_compute_panel_rects_layout():
    layout = LayoutSpec(rows=((0,), (1, 2)), page_width=1000, page_height=1200, margin=50, gutter=20)
    rects = compute_panel_rects(layout, 3)
    assert set(rects.keys()) == {0, 1, 2}
    # Top row spans full usable width
    assert rects[0][0] == 50
    assert rects[0][2] == 950
    # Bottom row split into two columns
    assert rects[1][2] < rects[2][0]
    assert rects[2][2] == 950


def test_compute_panel_rects_too_small_raises():
    with pytest.raises(ValueError, match="margin"):
        compute_panel_rects(LayoutSpec(page_width=40, page_height=40, margin=30), 1)


def test_render_dialogue_speech_thought_and_caption():
    base = Image.new("RGB", (600, 400), color="#224466")
    items = [
        DialogueItem(text="NEO-KOWLOON, 02:14 AM.", kind="caption", position="top-left"),
        DialogueItem(
            text="He is ten minutes late in this pouring rain.", kind="speech", speaker="Akira", position="bottom-right"
        ),
        DialogueItem(text="Maybe the bridge is closed.", kind="thought", position="top-right"),
        DialogueItem(text="Stacked bubble test.", kind="speech", position="top-left"),
    ]
    rendered = render_dialogue(base, items, font_size=20)
    assert rendered.size == base.size
    # Pixels should differ from uniform base background because bubbles were drawn
    assert rendered.tobytes() != base.tobytes()


def test_render_dialogue_missing_font_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_font(tmp_path / "nope.ttf", size=20)


def test_assemble_page_draws_all_panels():
    layout = LayoutSpec(rows=((0,), (1, 2)), page_width=800, page_height=1000, margin=20, gutter=10, border_width=3)
    panels = [
        PanelSpec.from_dict({"id": "p1", "tags": ["a"], "dialogue": [{"type": "caption", "text": "Intro"}]}),
        PanelSpec.from_dict({"id": "p2", "tags": ["b"]}),
        PanelSpec.from_dict(
            {"id": "p3", "tags": ["c"], "dialogue": [{"type": "speech", "text": "Go!", "position": "bottom-center"}]}
        ),
    ]
    imgs = [
        Image.new("RGB", (400, 200), color="#AA3333"),
        Image.new("RGB", (200, 300), color="#33AA33"),
        Image.new("RGB", (200, 300), color="#3333AA"),
    ]
    page = assemble_page(imgs, panels, layout, font_size=18)
    assert page.size == (800, 1000)

    with pytest.raises(ValueError, match="Expected 3"):
        assemble_page(imgs[:2], panels, layout)


@pytest.mark.parametrize("text", ["Gypsy jogging quietly, yep.", "ASHENVALE. THE HUNT.", "clean."])
def test_measured_line_height_covers_drawn_glyphs(text):
    """Regression: bubbles were sized from ink height, so glyphs drawn from the ascender line overflowed."""
    font = load_font(None, size=40)
    if not isinstance(font, ImageFont.FreeTypeFont):
        pytest.skip("needs a TrueType font")
    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    width, total, line_h = _measure_lines([text], font, draw)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    assert bottom <= line_h
    assert total >= bottom
    assert width >= right
