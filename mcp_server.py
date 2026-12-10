"""MCP (Model Context Protocol) server exposing comic-gen tools to Claude Desktop."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from comfy_client import ComfyUIClient, ComfyUIConfig, ComfyUIError
from comic_gen.bubbles import render_dialogue
from comic_gen.models import PageSpec, PanelSpec
from generate_page import generate_comic_page
from generate_page import generate_panel as run_generate_panel

ClientFactory = Callable[[], ComfyUIClient]


def _default_output_dir() -> Path:
    """Resolve the default output directory from COMFYUI_OUTPUT_DIR or ./output."""
    return Path(os.environ.get("COMFYUI_OUTPUT_DIR", "output")).expanduser().resolve()


def _default_client_factory() -> ComfyUIClient:
    """Create a ComfyUIClient configured from environment variables."""
    return ComfyUIClient(ComfyUIConfig.from_env())


def _run_panel_tool(
    spec: dict[str, Any],
    *,
    output_dir: str | None,
    client_factory: ClientFactory,
    fallback_output: Path,
) -> dict[str, Any]:
    """Validate and execute a single-panel generation request."""
    try:
        panel = PanelSpec.from_dict(spec)
        out_dir = Path(output_dir).expanduser().resolve() if output_dir else fallback_output
        out_path = out_dir / f"{panel.panel_id}.png"

        style_raw = spec.get("style_tags", [])
        style_tags = tuple(str(t) for t in style_raw) if isinstance(style_raw, list) else ()
        page_ctx = PageSpec(
            checkpoint=str(spec["checkpoint"]) if spec.get("checkpoint") else None,
            negative_prompt=str(spec["negative_prompt"]) if spec.get("negative_prompt") is not None else None,
            style_tags=style_tags,
            font=str(spec["font"]) if spec.get("font") else None,
            font_size=int(spec.get("font_size", 26)),
            panels=(panel,),
        )

        with client_factory() as client:
            image = run_generate_panel(panel, client=client, output_path=out_path, page=page_ctx)

        if panel.dialogue:
            lettered = render_dialogue(image, panel.dialogue, font_path=page_ctx.font, font_size=page_ctx.font_size)
            lettered.save(out_path, format="PNG")
            image = lettered

        return {
            "ok": True,
            "panel_id": panel.panel_id,
            "path": str(out_path),
            "width": image.width,
            "height": image.height,
            "seed": panel.seed,
        }
    except (ComfyUIError, ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}


def _run_page_tool(
    spec: dict[str, Any],
    *,
    output_dir: str | None,
    font: str | None,
    client_factory: ClientFactory,
    fallback_output: Path,
) -> dict[str, Any]:
    """Validate and execute a full comic page generation request."""
    try:
        page_spec = PageSpec.from_dict(spec)
        out_dir = Path(output_dir).expanduser().resolve() if output_dir else fallback_output

        with client_factory() as client:
            result = generate_comic_page(page_spec, client=client, output_dir=out_dir, font_path=font)

        return {
            "ok": True,
            "title": page_spec.title,
            "page_path": str(result.page_path),
            "panel_paths": [str(p) for p in result.panel_paths],
            "panel_count": len(result.panel_paths),
        }
    except (ComfyUIError, ValueError, FileNotFoundError) as exc:
        return {"ok": False, "error": str(exc)}


def create_server(
    *,
    client_factory: ClientFactory | None = None,
    default_output_dir: str | Path | None = None,
) -> FastMCP:
    """Create and configure the comic-gen FastMCP server instance."""
    factory = client_factory or _default_client_factory
    fallback_out = Path(default_output_dir).expanduser().resolve() if default_output_dir else _default_output_dir()

    server = FastMCP(
        name="comic-gen",
        instructions=(
            "Local AI comic-page generation pipeline backed by ComfyUI (SDXL/Illustrious). "
            "Use generate_panel to iterate on a single panel and generate_page to render and "
            "assemble a multi-panel comic page with speech bubbles and captions."
        ),
    )

    @server.tool(
        name="generate_panel",
        description=(
            "Generate a single comic panel via local ComfyUI. Pass a panel spec dict with "
            "'tags' (list of booru tags), 'shot' (camera/composition description), optional "
            "'seed', 'width', 'height', 'steps', 'cfg', 'checkpoint', 'negative_prompt', "
            "'lora', 'character_ref' (IPAdapter), 'controlnet', and 'dialogue'."
        ),
    )
    def generate_panel(spec: dict[str, Any], output_dir: str | None = None) -> dict[str, Any]:
        """Generate one comic panel image and return its saved file path and metadata."""
        return _run_panel_tool(spec, output_dir=output_dir, client_factory=factory, fallback_output=fallback_out)

    @server.tool(
        name="generate_page",
        description=(
            "Generate all panels in a comic page spec via local ComfyUI, assemble them into "
            "a bordered page grid with Pillow, and render speech bubbles and captions. Pass "
            "a page spec dict matching page_spec.example.json (with 'panels', optional 'layout', "
            "'style_tags', 'checkpoint', 'negative_prompt', 'font', and 'font_size')."
        ),
    )
    def generate_page(
        spec: dict[str, Any],
        output_dir: str | None = None,
        font: str | None = None,
    ) -> dict[str, Any]:
        """Generate a full comic page PNG plus individual per-panel PNGs."""
        return _run_page_tool(
            spec,
            output_dir=output_dir,
            font=font,
            client_factory=factory,
            fallback_output=fallback_out,
        )

    return server


mcp = create_server()


def main() -> None:
    """Run the comic-gen MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
