"""Typed domain models for comic page and panel specifications."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

DialogueType = Literal["speech", "thought", "caption"]
BubblePosition = Literal[
    "top-left",
    "top-center",
    "top-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
]

VALID_DIALOGUE_TYPES: frozenset[str] = frozenset({"speech", "thought", "caption"})
VALID_POSITIONS: frozenset[str] = frozenset(
    {"top-left", "top-center", "top-right", "bottom-left", "bottom-center", "bottom-right"}
)


@dataclass(frozen=True)
class DialogueItem:
    """A single speech bubble, thought bubble, or narration caption on a panel."""

    text: str
    kind: DialogueType = "speech"
    speaker: str | None = None
    position: BubblePosition = "top-left"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, context: str = "dialogue") -> DialogueItem:
        """Parse and validate a dialogue entry."""
        text = str(raw.get("text", "")).strip()
        if not text:
            raise ValueError(f"{context}: 'text' must be a non-empty string.")
        raw_kind = str(raw.get("type", raw.get("kind", "speech"))).lower()
        if raw_kind not in VALID_DIALOGUE_TYPES:
            raise ValueError(f"{context}: invalid type '{raw_kind}', expected one of {sorted(VALID_DIALOGUE_TYPES)}.")
        raw_pos = str(raw.get("position", "top-left")).lower()
        if raw_pos not in VALID_POSITIONS:
            raise ValueError(f"{context}: invalid position '{raw_pos}', expected one of {sorted(VALID_POSITIONS)}.")
        speaker = raw.get("speaker")
        return cls(
            text=text,
            kind=raw_kind,  # type: ignore[arg-type]
            speaker=str(speaker).strip() if speaker else None,
            position=raw_pos,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class LoraSpec:
    """Optional LoRA model configuration for a panel."""

    name: str
    strength: float = 0.8
    clip_strength: float | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LoraSpec:
        """Parse a LoRA block."""
        name = str(raw.get("name", "")).strip()
        if not name:
            raise ValueError("lora.name must be a non-empty string.")
        strength = float(raw.get("strength", 0.8))
        clip_raw = raw.get("clip_strength")
        return cls(name=name, strength=strength, clip_strength=float(clip_raw) if clip_raw is not None else None)


@dataclass(frozen=True)
class CharacterRefSpec:
    """Optional IPAdapter character reference image for consistency across panels."""

    image: str
    weight: float = 0.65
    model: str | None = None
    clip_vision: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CharacterRefSpec:
        """Parse a character reference block."""
        image = str(raw.get("image", "")).strip()
        if not image:
            raise ValueError("character_ref.image must be a non-empty path or filename.")
        return cls(
            image=image,
            weight=float(raw.get("weight", 0.65)),
            model=str(raw["model"]).strip() if raw.get("model") else None,
            clip_vision=str(raw["clip_vision"]).strip() if raw.get("clip_vision") else None,
        )


@dataclass(frozen=True)
class ControlNetSpec:
    """Optional ControlNet guide image (lineart / openpose) for a panel."""

    image: str
    model: str = "controlnet-openpose-sdxl.safetensors"
    strength: float = 0.75
    start_percent: float = 0.0
    end_percent: float = 0.85

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ControlNetSpec:
        """Parse a ControlNet block."""
        image = str(raw.get("image", "")).strip()
        if not image:
            raise ValueError("controlnet.image must be a non-empty path or filename.")
        return cls(
            image=image,
            model=str(raw.get("model", "controlnet-openpose-sdxl.safetensors")).strip(),
            strength=float(raw.get("strength", 0.75)),
            start_percent=float(raw.get("start_percent", 0.0)),
            end_percent=float(raw.get("end_percent", 0.85)),
        )


@dataclass(frozen=True)
class InpaintSpec:
    """A second pass that repaints one region of a generated panel (e.g. fix a prop or add a detail).

    Give exactly one of ``region`` (fractions ``[x0, y0, x1, y1]`` of the panel, 0..1) or ``mask``
    (path to an image whose white pixels are repainted). ``tags`` describe only what should appear
    inside the region; page ``style_tags`` are prepended automatically.
    """

    tags: tuple[str, ...]
    region: tuple[float, float, float, float] | None = None
    mask: str | None = None
    denoise: float = 0.85
    grow: int = 24
    seed: int | None = None

    def build_prompt(self, style_tags: tuple[str, ...] = ()) -> str:
        """Combine page style tags with this pass's tags."""
        return ", ".join(t.strip() for t in (*style_tags, *self.tags) if t.strip())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, context: str = "inpaint") -> InpaintSpec:
        """Parse and validate an inpaint pass."""
        tags = _parse_tags(raw.get("tags", []), context=context)
        if not tags:
            raise ValueError(f"{context}: 'tags' must describe what to paint in the region.")
        region = _parse_region(raw["region"], context=context) if raw.get("region") is not None else None
        mask = str(raw["mask"]).strip() if raw.get("mask") else None
        if (region is None) == (mask is None):
            raise ValueError(f"{context}: give exactly one of 'region' or 'mask'.")
        denoise = float(raw.get("denoise", 0.85))
        if not 0.0 < denoise <= 1.0:
            raise ValueError(f"{context}: 'denoise' must be in (0, 1], got {denoise}.")
        grow = int(raw.get("grow", 24))
        if grow < 0:
            raise ValueError(f"{context}: 'grow' must be >= 0, got {grow}.")
        return cls(
            tags=tags,
            region=region,
            mask=mask,
            denoise=denoise,
            grow=grow,
            seed=int(raw["seed"]) if raw.get("seed") is not None else None,
        )


def _parse_tags(raw_tags: Any, *, context: str) -> tuple[str, ...]:
    """Accept tags as a list of strings or one comma-separated string."""
    if isinstance(raw_tags, str):
        return tuple(t.strip() for t in raw_tags.split(",") if t.strip())
    if isinstance(raw_tags, list):
        return tuple(str(t).strip() for t in raw_tags if str(t).strip())
    raise ValueError(f"{context}: 'tags' must be a list of strings or comma-separated string.")


def _parse_region(raw: Any, *, context: str) -> tuple[float, float, float, float]:
    """Validate a fractional [x0, y0, x1, y1] box."""
    if not isinstance(raw, list | tuple) or len(raw) != 4:
        raise ValueError(f"{context}: 'region' must be [x0, y0, x1, y1] fractions of the panel.")
    x0, y0, x1, y1 = (float(v) for v in raw)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"{context}: 'region' needs 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {list(raw)}.")
    return (x0, y0, x1, y1)


@dataclass(frozen=True)
class PanelSpec:
    """Specification for generating a single comic panel."""

    panel_id: str
    tags: tuple[str, ...] = ()
    shot: str = ""
    negative_prompt: str | None = None
    checkpoint: str | None = None
    seed: int = 42
    steps: int = 28
    cfg: float = 6.5
    width: int = 832
    height: int = 1216
    sampler: str | None = None
    scheduler: str | None = None
    lora: LoraSpec | None = None
    character_ref: CharacterRefSpec | None = None
    controlnet: ControlNetSpec | None = None
    inpaint: tuple[InpaintSpec, ...] = ()
    dialogue: tuple[DialogueItem, ...] = ()

    def build_prompt(self, style_tags: tuple[str, ...] = ()) -> str:
        """Combine page style tags, panel tags, and shot description into a prompt string."""
        parts: list[str] = [t.strip() for t in (*style_tags, *self.tags) if t.strip()]
        if self.shot.strip():
            parts.append(self.shot.strip())
        return ", ".join(parts)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, index: int = 0) -> PanelSpec:
        """Parse and validate a panel specification."""
        panel_id = str(raw.get("id", f"panel_{index + 1:02d}")).strip() or f"panel_{index + 1:02d}"
        tags = _parse_tags(raw.get("tags", []), context=f"Panel '{panel_id}'")

        shot = str(raw.get("shot", "")).strip()
        if not tags and not shot:
            raise ValueError(f"Panel '{panel_id}': provide at least 'tags' or 'shot'.")

        width = int(raw.get("width", 832))
        height = int(raw.get("height", 1216))
        if width < 64 or height < 64:
            raise ValueError(f"Panel '{panel_id}': width and height must be >= 64 (got {width}x{height}).")

        dialogue_raw = raw.get("dialogue", [])
        if not isinstance(dialogue_raw, list):
            raise ValueError(f"Panel '{panel_id}': 'dialogue' must be a list.")
        dialogue = tuple(
            DialogueItem.from_dict(item, context=f"Panel '{panel_id}' dialogue[{i}]")
            for i, item in enumerate(dialogue_raw)
        )

        lora = LoraSpec.from_dict(raw["lora"]) if raw.get("lora") else None
        char_ref = CharacterRefSpec.from_dict(raw["character_ref"]) if raw.get("character_ref") else None
        controlnet = ControlNetSpec.from_dict(raw["controlnet"]) if raw.get("controlnet") else None
        inpaint_raw = raw.get("inpaint", [])
        if not isinstance(inpaint_raw, list):
            raise ValueError(f"Panel '{panel_id}': 'inpaint' must be a list of inpaint passes.")
        inpaint = tuple(
            InpaintSpec.from_dict(item, context=f"Panel '{panel_id}' inpaint[{i}]")
            for i, item in enumerate(inpaint_raw)
        )

        return cls(
            panel_id=panel_id,
            tags=tags,
            shot=shot,
            negative_prompt=str(raw["negative_prompt"]) if raw.get("negative_prompt") is not None else None,
            checkpoint=str(raw["checkpoint"]) if raw.get("checkpoint") else None,
            seed=int(raw.get("seed", 42 + index)),
            steps=int(raw.get("steps", 28)),
            cfg=float(raw.get("cfg", 6.5)),
            width=width,
            height=height,
            sampler=str(raw["sampler"]) if raw.get("sampler") else None,
            scheduler=str(raw["scheduler"]) if raw.get("scheduler") else None,
            lora=lora,
            character_ref=char_ref,
            controlnet=controlnet,
            inpaint=inpaint,
            dialogue=dialogue,
        )


@dataclass(frozen=True)
class LayoutSpec:
    """Page grid geometry and border styling."""

    rows: tuple[tuple[int, ...], ...] = ()
    columns: int = 2
    page_width: int = 1600
    page_height: int = 2200
    gutter: int = 24
    margin: int = 40
    border_width: int = 4
    background_color: str = "#FFFFFF"
    border_color: str = "#111111"

    def resolve_rows(self, panel_count: int) -> list[list[int]]:
        """Return explicit panel-index rows, auto-chunking by columns when rows is omitted."""
        if self.rows:
            resolved = [list(r) for r in self.rows]
            seen = [idx for row in resolved for idx in row]
            for idx in seen:
                if idx < 0 or idx >= panel_count:
                    raise ValueError(f"Layout row references panel index {idx}, but page has {panel_count} panels.")
            return resolved
        cols = max(1, self.columns)
        return [list(range(i, min(i + cols, panel_count))) for i in range(0, panel_count, cols)]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LayoutSpec:
        """Parse and validate a page layout block."""
        raw_rows = raw.get("rows", [])
        rows: tuple[tuple[int, ...], ...] = ()
        if raw_rows:
            if not isinstance(raw_rows, list) or not all(isinstance(r, list) and r for r in raw_rows):
                raise ValueError("layout.rows must be a list of non-empty lists of panel indices.")
            rows = tuple(tuple(int(idx) for idx in row) for row in raw_rows)

        return cls(
            rows=rows,
            columns=int(raw.get("columns", 2)),
            page_width=int(raw.get("page_width", 1600)),
            page_height=int(raw.get("page_height", 2200)),
            gutter=int(raw.get("gutter", 24)),
            margin=int(raw.get("margin", 40)),
            border_width=int(raw.get("border_width", 4)),
            background_color=str(raw.get("background_color", "#FFFFFF")),
            border_color=str(raw.get("border_color", "#111111")),
        )


@dataclass(frozen=True)
class PageSpec:
    """Complete specification for generating and assembling a comic page."""

    title: str = "Untitled Page"
    checkpoint: str | None = None
    negative_prompt: str | None = None
    style_tags: tuple[str, ...] = ()
    font: str | None = None
    font_size: int = 26
    layout: LayoutSpec = field(default_factory=LayoutSpec)
    panels: tuple[PanelSpec, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PageSpec:
        """Parse and validate a full page spec dictionary."""
        raw_panels = raw.get("panels")
        if not isinstance(raw_panels, list) or not raw_panels:
            raise ValueError("Page spec must contain a non-empty 'panels' list.")

        panels = tuple(PanelSpec.from_dict(p, index=i) for i, p in enumerate(raw_panels))
        layout = LayoutSpec.from_dict(raw.get("layout", {}))
        layout.resolve_rows(len(panels))

        raw_style = raw.get("style_tags", [])
        style_tags = tuple(str(t).strip() for t in raw_style if str(t).strip()) if isinstance(raw_style, list) else ()

        return cls(
            title=str(raw.get("title", "Untitled Page")),
            checkpoint=str(raw["checkpoint"]) if raw.get("checkpoint") else None,
            negative_prompt=str(raw["negative_prompt"]) if raw.get("negative_prompt") is not None else None,
            style_tags=style_tags,
            font=str(raw["font"]) if raw.get("font") else None,
            font_size=int(raw.get("font_size", 26)),
            layout=layout,
            panels=panels,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> PageSpec:
        """Load and validate a PageSpec from a JSON file."""
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Page spec '{file_path}' must be a JSON object.")
        return cls.from_dict(data)
