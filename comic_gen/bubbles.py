"""Pillow speech-bubble, thought-bubble, and caption-box renderer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from comic_gen.models import BubblePosition, DialogueItem

FontType = ImageFont.FreeTypeFont | ImageFont.ImageFont

_FALLBACK_FONTS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/comicbd.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def load_font(font_path: str | Path | None = None, size: int = 26) -> FontType:
    """Load a TrueType font from font_path, falling back to system fonts or Pillow's default."""
    if font_path is not None:
        candidate = Path(font_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"Font file not found: '{candidate}'")
        return ImageFont.truetype(str(candidate), size=size)

    for fallback in _FALLBACK_FONTS:
        if Path(fallback).is_file():
            try:
                return ImageFont.truetype(fallback, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_text(text: str, font: FontType, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    """Word-wrap text so each line fits within max_width pixels."""
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _measure_lines(
    lines: Sequence[str],
    font: FontType,
    draw: ImageDraw.ImageDraw,
    line_spacing: int = 6,
) -> tuple[int, int, int]:
    """Return (max_line_width, total_height, line_height) for wrapped text lines.

    Line height comes from the font's full ascent + descent rather than each line's ink box, because
    ``draw.text`` positions text from the ascender line: ink-only heights ignore the space above the
    glyphs and below the baseline, so descenders (g, p, y, ',') would overflow the bubble.
    """
    widths: list[int] = []
    bottoms: list[int] = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(int(bbox[2]))
        bottoms.append(int(bbox[3]))
    if isinstance(font, ImageFont.FreeTypeFont):
        ascent, descent = font.getmetrics()
        bottoms.append(ascent + descent)
    line_height = max(bottoms, default=16)
    total_height = line_height * len(lines) + line_spacing * max(0, len(lines) - 1)
    return max(widths, default=0), total_height, line_height


def _anchor_box(
    position: BubblePosition,
    panel_size: tuple[int, int],
    box_size: tuple[int, int],
    inset: int,
    stack_offset: int,
) -> tuple[int, int, int, int]:
    """Compute (x0, y0, x1, y1) inside a panel for a given named position."""
    pw, ph = panel_size
    bw, bh = box_size

    if position.endswith("left"):
        x0 = inset
    elif position.endswith("right"):
        x0 = max(inset, pw - bw - inset)
    else:
        x0 = max(inset, (pw - bw) // 2)

    y0 = inset + stack_offset if position.startswith("top") else max(inset, ph - bh - inset - stack_offset)

    return x0, y0, min(pw - inset, x0 + bw), min(ph - inset, y0 + bh)


def _draw_bubble_shape(
    draw: ImageDraw.ImageDraw,
    item: DialogueItem,
    box: tuple[int, int, int, int],
) -> None:
    """Draw the background shape (caption box, speech bubble, or thought bubble)."""
    x0, y0, x1, y1 = box
    if item.kind == "caption":
        draw.rectangle(box, fill="#FFF3C4", outline="#111111", width=3)
        return

    radius = min(22, max(8, (y1 - y0) // 3))
    draw.rounded_rectangle(box, radius=radius, fill="#FFFFFF", outline="#111111", width=3)

    if item.kind == "speech":
        tail_x = x0 + max(24, (x1 - x0) // 4)
        if item.position.startswith("top"):
            tail = [(tail_x, y1 - 2), (tail_x + 16, y1 - 2), (tail_x - 6, y1 + 16)]
        else:
            tail = [(tail_x, y0 + 2), (tail_x + 16, y0 + 2), (tail_x - 6, y0 - 16)]
        draw.polygon(tail, fill="#FFFFFF", outline="#111111")
    elif item.kind == "thought":
        dot_x = x0 + max(24, (x1 - x0) // 4)
        direction = 1 if item.position.startswith("top") else -1
        base_y = y1 if direction > 0 else y0
        draw.ellipse(
            (dot_x - 5, base_y + direction * 6, dot_x + 5, base_y + direction * 16),
            fill="#FFFFFF",
            outline="#111111",
            width=2,
        )
        draw.ellipse(
            (dot_x - 12, base_y + direction * 18, dot_x - 6, base_y + direction * 24),
            fill="#FFFFFF",
            outline="#111111",
            width=2,
        )


def render_dialogue(
    image: Image.Image,
    dialogue: Sequence[DialogueItem],
    *,
    font_path: str | Path | None = None,
    font_size: int = 26,
) -> Image.Image:
    """Render all speech bubbles, thought bubbles, and captions onto a copy of image."""
    if not dialogue:
        return image.copy()

    canvas = image.copy().convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    font = load_font(font_path, size=font_size)

    panel_w, panel_h = canvas.size
    inset = max(12, min(panel_w, panel_h) // 30)
    pad_x = max(14, font_size // 2)
    pad_y = max(10, font_size // 3)
    line_spacing = max(4, font_size // 4)
    max_text_w = max(80, int(panel_w * 0.58) - 2 * pad_x)

    offsets: dict[BubblePosition, int] = {}
    for item in dialogue:
        display_text = f"{item.speaker.upper()}: {item.text}" if item.speaker and item.kind != "caption" else item.text
        lines = wrap_text(display_text, font, max_text_w, draw)
        text_w, text_h, line_h = _measure_lines(lines, font, draw, line_spacing=line_spacing)

        box_w = min(panel_w - 2 * inset, text_w + 2 * pad_x)
        box_h = min(panel_h - 2 * inset, text_h + 2 * pad_y)
        stack_offset = offsets.get(item.position, 0)
        box = _anchor_box(item.position, (panel_w, panel_h), (box_w, box_h), inset, stack_offset)
        offsets[item.position] = stack_offset + box_h + 18

        _draw_bubble_shape(draw, item, box)

        cursor_y = box[1] + pad_y
        for line in lines:
            draw.text((box[0] + pad_x, cursor_y), line, fill="#111111", font=font)
            cursor_y += line_h + line_spacing

    return canvas.convert("RGB")
