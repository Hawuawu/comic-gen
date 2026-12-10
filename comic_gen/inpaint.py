"""Build the masked input image for an inpaint pass."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from comic_gen.models import InpaintSpec


def build_mask(step: InpaintSpec, size: tuple[int, int], base_dir: Path | None = None) -> Image.Image:
    """Return an "L" mask of ``size`` where 255 marks pixels to repaint."""
    width, height = size
    if step.region is not None:
        x0, y0, x1, y1 = step.region
        mask = Image.new("L", size, 0)
        box = (round(x0 * width), round(y0 * height), round(x1 * width) - 1, round(y1 * height) - 1)
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        return mask

    assert step.mask is not None  # guaranteed by InpaintSpec.from_dict
    path = Path(step.mask)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if not path.is_file():
        raise FileNotFoundError(f"Inpaint mask not found: '{path}'")
    with Image.open(path) as opened:
        gray = opened.convert("L").resize(size, Image.Resampling.NEAREST)
    return gray.point(lambda v: 255 if v > 127 else 0)


def build_inpaint_input(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Encode ``mask`` as transparency on ``image``.

    ComfyUI's LoadImage turns alpha into its MASK output as ``1 - alpha``, so the regions to repaint
    are made fully transparent while the RGB values underneath are kept for the inpaint model.
    """
    if mask.size != image.size:
        raise ValueError(f"Mask size {mask.size} does not match image size {image.size}.")
    rgba = image.convert("RGBA")
    rgba.putalpha(ImageOps.invert(mask.convert("L")))
    return rgba
