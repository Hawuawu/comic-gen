"""Comic page grid layout calculator and Pillow page assembler."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from comic_gen.bubbles import render_dialogue
from comic_gen.models import LayoutSpec, PanelSpec

Rect = tuple[int, int, int, int]


def compute_panel_rects(layout: LayoutSpec, panel_count: int) -> dict[int, Rect]:
    """Compute (x0, y0, x1, y1) pixel rectangles for every panel index in the page grid."""
    rows = layout.resolve_rows(panel_count)
    num_rows = len(rows)
    usable_w = layout.page_width - 2 * layout.margin
    usable_h = layout.page_height - 2 * layout.margin
    if usable_w <= 0 or usable_h <= 0:
        raise ValueError("Page dimensions are too small for the configured margin.")

    row_height = (usable_h - layout.gutter * (num_rows - 1)) // num_rows
    if row_height <= 0:
        raise ValueError("Not enough vertical space for the configured rows and gutter.")

    rects: dict[int, Rect] = {}
    for row_idx, row in enumerate(rows):
        num_cols = len(row)
        col_width = (usable_w - layout.gutter * (num_cols - 1)) // num_cols
        if col_width <= 0:
            raise ValueError(f"Not enough horizontal space for row {row_idx} ({num_cols} panels).")

        y0 = layout.margin + row_idx * (row_height + layout.gutter)
        y1 = layout.page_height - layout.margin if row_idx == num_rows - 1 else y0 + row_height
        for col_idx, panel_idx in enumerate(row):
            x0 = layout.margin + col_idx * (col_width + layout.gutter)
            x1 = layout.page_width - layout.margin if col_idx == num_cols - 1 else x0 + col_width
            rects[panel_idx] = (x0, y0, x1, y1)

    return rects


def assemble_page(
    panel_images: Sequence[Image.Image],
    panels: Sequence[PanelSpec],
    layout: LayoutSpec,
    *,
    font_path: str | Path | None = None,
    font_size: int = 26,
) -> Image.Image:
    """Assemble panel images into a bordered comic page grid with dialogue bubbles."""
    if len(panel_images) != len(panels):
        raise ValueError(f"Expected {len(panels)} panel images, got {len(panel_images)}.")

    rects = compute_panel_rects(layout, len(panels))
    page = Image.new("RGB", (layout.page_width, layout.page_height), color=layout.background_color)
    draw = ImageDraw.Draw(page)

    for idx, (img, panel) in enumerate(zip(panel_images, panels, strict=True)):
        rect = rects.get(idx)
        if rect is None:
            continue
        x0, y0, x1, y1 = rect
        cell_w, cell_h = x1 - x0, y1 - y0
        fitted = ImageOps.fit(img.convert("RGB"), (cell_w, cell_h), method=Image.Resampling.LANCZOS)
        with_dialogue = render_dialogue(fitted, panel.dialogue, font_path=font_path, font_size=font_size)
        page.paste(with_dialogue, (x0, y0))
        if layout.border_width > 0:
            draw.rectangle(rect, outline=layout.border_color, width=layout.border_width)

    return page
