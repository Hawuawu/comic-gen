"""CLI and library for generating full comic pages from a JSON page specification."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from comfy_client import ComfyUIClient, ComfyUIConfig, ComfyUIError, ProgressCallback
from comic_gen.inpaint import build_inpaint_input, build_mask
from comic_gen.layout import assemble_page
from comic_gen.models import InpaintSpec, PageSpec, PanelSpec
from comic_gen.workflow import load_workflow_template, render_workflow


@dataclass(frozen=True)
class PageGenerationResult:
    """Paths written by a comic page generation run."""

    page_path: Path
    panel_paths: tuple[Path, ...]


def _resolve_input_image(image_ref: str, client: ComfyUIClient, base_dir: Path | None) -> str:
    """Upload a local image path to ComfyUI, or pass through a server-side filename."""
    candidate = Path(image_ref)
    if not candidate.is_absolute() and base_dir is not None:
        resolved = base_dir / candidate
        if resolved.is_file():
            return client.upload_image(resolved)
    if candidate.is_file():
        return client.upload_image(candidate)
    return image_ref


def build_panel_workflow(
    panel: PanelSpec,
    *,
    page: PageSpec | None = None,
    ipadapter_image: str = "",
    controlnet_image: str = "",
) -> dict[str, Any]:
    """Select and render the ComfyUI workflow JSON for a single panel."""
    template_name = "controlnet_panel" if panel.controlnet is not None else "txt2img_panel"
    template = load_workflow_template(template_name)

    style_tags = page.style_tags if page else ()
    params = _shared_params(panel, page)
    params.update(
        {
            "PROMPT": panel.build_prompt(style_tags),
            "WIDTH": panel.width,
            "HEIGHT": panel.height,
            "OUTPUT_PREFIX": panel.panel_id,
        }
    )

    if panel.character_ref is not None:
        params["IPADAPTER_IMAGE"] = ipadapter_image or panel.character_ref.image
        params["IPADAPTER_WEIGHT"] = panel.character_ref.weight
        if panel.character_ref.model:
            params["IPADAPTER_MODEL"] = panel.character_ref.model
        if panel.character_ref.clip_vision:
            params["CLIP_VISION_MODEL"] = panel.character_ref.clip_vision

    if panel.controlnet is not None:
        params["CONTROLNET_IMAGE"] = controlnet_image or panel.controlnet.image
        params["CONTROLNET_MODEL"] = panel.controlnet.model
        params["CONTROLNET_STRENGTH"] = panel.controlnet.strength
        params["CONTROLNET_START"] = panel.controlnet.start_percent
        params["CONTROLNET_END"] = panel.controlnet.end_percent

    return render_workflow(template, params)


def build_inpaint_workflow(
    panel: PanelSpec,
    step: InpaintSpec,
    *,
    page: PageSpec | None = None,
    inpaint_image: str = "",
    index: int = 0,
) -> dict[str, Any]:
    """Render the inpaint workflow that repaints one masked region of an already-generated panel."""
    style_tags = page.style_tags if page else ()
    params = _shared_params(panel, page)
    params.update(
        {
            "PROMPT": step.build_prompt(style_tags),
            "SEED": step.seed if step.seed is not None else panel.seed + 1000 + index,
            "INPAINT_IMAGE": inpaint_image,
            "INPAINT_DENOISE": step.denoise,
            "INPAINT_GROW": step.grow,
            "OUTPUT_PREFIX": f"{panel.panel_id}_inpaint{index + 1}",
        }
    )
    return render_workflow(load_workflow_template("inpaint_panel"), params)


def _shared_params(panel: PanelSpec, page: PageSpec | None) -> dict[str, Any]:
    """Parameters common to a panel's base render and its inpaint passes (model, sampling, LoRA)."""
    params: dict[str, Any] = {
        "SEED": panel.seed,
        "STEPS": panel.steps,
        "CFG": panel.cfg,
    }

    checkpoint = panel.checkpoint or (page.checkpoint if page else None)
    if checkpoint:
        params["CHECKPOINT"] = checkpoint

    neg = panel.negative_prompt if panel.negative_prompt is not None else (page.negative_prompt if page else None)
    if neg is not None:
        params["NEGATIVE_PROMPT"] = neg

    if panel.sampler:
        params["SAMPLER"] = panel.sampler
    if panel.scheduler:
        params["SCHEDULER"] = panel.scheduler

    if panel.lora is not None:
        params["LORA_NAME"] = panel.lora.name
        params["LORA_STRENGTH"] = panel.lora.strength
        params["LORA_CLIP_STRENGTH"] = (
            panel.lora.clip_strength if panel.lora.clip_strength is not None else panel.lora.strength
        )
    return params


def generate_panel(
    panel: PanelSpec,
    *,
    client: ComfyUIClient,
    output_path: Path,
    page: PageSpec | None = None,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> Image.Image:
    """Generate one panel via ComfyUI, save its PNG to output_path, and return the PIL Image.

    When the panel has ``inpaint`` passes, the untouched base render is also kept next to it as
    ``<panel_id>_base.png`` so a bad pass can be compared against (or re-run from) the original.
    """
    ip_img = ""
    if panel.character_ref is not None:
        ip_img = _resolve_input_image(panel.character_ref.image, client, base_dir)

    cn_img = ""
    if panel.controlnet is not None:
        cn_img = _resolve_input_image(panel.controlnet.image, client, base_dir)

    workflow = build_panel_workflow(panel, page=page, ipadapter_image=ip_img, controlnet_image=cn_img)
    images = client.run_workflow(workflow, on_progress=on_progress)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = images[0].data
    if panel.inpaint:
        output_path.with_name(f"{output_path.stem}_base.png").write_bytes(data)
        for index, step in enumerate(panel.inpaint):
            data = _run_inpaint_pass(
                panel, step, index, data, client=client, page=page, base_dir=base_dir, on_progress=on_progress
            )

    output_path.write_bytes(data)
    with Image.open(io.BytesIO(data)) as opened:
        rgb: Image.Image = opened.convert("RGB")
        return rgb


def _run_inpaint_pass(  # noqa: PLR0913 - keyword-only context mirrors generate_panel
    panel: PanelSpec,
    step: InpaintSpec,
    index: int,
    image_data: bytes,
    *,
    client: ComfyUIClient,
    page: PageSpec | None,
    base_dir: Path | None,
    on_progress: ProgressCallback | None,
) -> bytes:
    """Upload the current panel with the pass's mask as transparency, repaint it, and return the new PNG bytes."""
    with Image.open(io.BytesIO(image_data)) as opened:
        current = opened.convert("RGB")
    masked = build_inpaint_input(current, build_mask(step, current.size, base_dir))
    with tempfile.TemporaryDirectory(prefix="comic_gen_inpaint_") as tmp:
        upload_path = Path(tmp) / f"{panel.panel_id}_inpaint{index + 1}_input.png"
        masked.save(upload_path, format="PNG")
        uploaded = client.upload_image(upload_path)
    workflow = build_inpaint_workflow(panel, step, page=page, inpaint_image=uploaded, index=index)
    images = client.run_workflow(workflow, on_progress=on_progress)
    return images[0].data


def generate_comic_page(
    spec: PageSpec,
    *,
    client: ComfyUIClient,
    output_dir: str | Path,
    font_path: str | Path | None = None,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> PageGenerationResult:
    """Generate every panel in spec, save per-panel PNGs, and assemble the final page PNG."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel_images: list[Image.Image] = []
    panel_paths: list[Path] = []
    for panel in spec.panels:
        panel_file = out / f"{panel.panel_id}.png"
        img = generate_panel(
            panel,
            client=client,
            output_path=panel_file,
            page=spec,
            base_dir=base_dir,
            on_progress=on_progress,
        )
        panel_images.append(img)
        panel_paths.append(panel_file)

    resolved_font = font_path if font_path is not None else spec.font
    page_img = assemble_page(
        panel_images,
        spec.panels,
        spec.layout,
        font_path=resolved_font,
        font_size=spec.font_size,
    )
    page_file = out / "page.png"
    page_img.save(page_file, format="PNG")
    return PageGenerationResult(page_path=page_file, panel_paths=tuple(panel_paths))


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for generate_page."""
    parser = argparse.ArgumentParser(description="Generate a comic page from a JSON page specification.")
    parser.add_argument("spec", help="Path to the JSON page specification file")
    parser.add_argument("--output-dir", "-o", default="output", help="Directory for per-panel PNGs and page.png")
    parser.add_argument("--host", default=None, help="ComfyUI host (default: COMFYUI_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="ComfyUI port (default: COMFYUI_PORT or 8188)")
    parser.add_argument("--timeout", type=float, default=None, help="Per-panel timeout in seconds (default: 300)")
    parser.add_argument("--font", default=None, help="Path to a TrueType (.ttf/.otf) font for speech bubbles")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate spec and print workflows without calling ComfyUI"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating a comic page."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        spec_path = Path(args.spec)
        spec = PageSpec.from_json_file(spec_path)

        if args.dry_run:
            workflows: dict[str, Any] = {}
            for panel in spec.panels:
                workflows[panel.panel_id] = build_panel_workflow(panel, page=spec)
                for i, step in enumerate(panel.inpaint):
                    workflows[f"{panel.panel_id}:inpaint{i + 1}"] = build_inpaint_workflow(
                        panel, step, page=spec, inpaint_image="<panel with mask>", index=i
                    )
            print(json.dumps(workflows, indent=2))
            return 0

        config = ComfyUIConfig.from_env(host=args.host, port=args.port, timeout=args.timeout)
        with ComfyUIClient(config) as client:
            client.health_check()
            result = generate_comic_page(
                spec,
                client=client,
                output_dir=args.output_dir,
                font_path=args.font,
                base_dir=spec_path.parent,
                on_progress=lambda step, total, node: print(f"  [{node}] {step}/{total}", file=sys.stderr),
            )
        print(f"Page saved: {result.page_path}")
        for p in result.panel_paths:
            print(f"  Panel: {p}")
        return 0
    except (ComfyUIError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
