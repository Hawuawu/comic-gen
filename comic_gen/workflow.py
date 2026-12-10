"""Workflow JSON template loader, placeholder renderer, and optional-node pruner."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows"

_EXACT_TOKEN_RE = re.compile(r"^\{\{([A-Z0-9_]+)\}\}$")
_INLINE_TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")

DEFAULT_WORKFLOW_PARAMS: dict[str, Any] = {
    "CHECKPOINT": "illustriousXL_v01.safetensors",
    "PROMPT": "masterpiece, best quality",
    "NEGATIVE_PROMPT": (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
        "fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, "
        "watermark, blurry"
    ),
    "SEED": 42,
    "STEPS": 28,
    "CFG": 6.5,
    "SAMPLER": "euler_ancestral",
    "SCHEDULER": "normal",
    "CLIP_SKIP": -2,
    "WIDTH": 832,
    "HEIGHT": 1216,
    "LORA_NAME": "",
    "LORA_STRENGTH": 0.8,
    "LORA_CLIP_STRENGTH": 0.8,
    # NoobAI's IP-Adapter: the generic SDXL ip-adapter-plus (ViT-H) over-saturates ("fries")
    # Illustrious/NoobAI checkpoints even at weight ~0.3. Override per panel via character_ref.model.
    "IPADAPTER_MODEL": "noob_ipa_mark1.safetensors",
    "CLIP_VISION_MODEL": "CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors",
    "IPADAPTER_IMAGE": "",
    "IPADAPTER_WEIGHT": 0.65,
    "CONTROLNET_MODEL": "controlnet-openpose-sdxl.safetensors",
    "CONTROLNET_IMAGE": "",
    "CONTROLNET_STRENGTH": 0.75,
    "CONTROLNET_START": 0.0,
    "CONTROLNET_END": 0.85,
    "OUTPUT_PREFIX": "comic_panel",
    "INPAINT_IMAGE": "",
    "INPAINT_DENOISE": 0.85,
    "INPAINT_GROW": 24,
}


def resolve_workflow_path(name_or_path: str | Path) -> Path:
    """Resolve a workflow template name (e.g. 'txt2img_panel') or file path."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    bundled = WORKFLOWS_DIR / f"{candidate.name}.json" if not candidate.suffix else WORKFLOWS_DIR / candidate.name
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"Workflow template '{name_or_path}' not found (checked '{candidate}' and '{bundled}').")


def load_workflow_template(name_or_path: str | Path) -> dict[str, Any]:
    """Load a ComfyUI API-format workflow JSON template."""
    path = resolve_workflow_path(name_or_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Workflow template '{path}' must be a JSON object mapping node IDs to nodes.")
    return data


def _substitute_value(value: Any, values: Mapping[str, Any]) -> Any:
    """Recursively substitute {{PLACEHOLDER}} tokens in a JSON structure."""
    if isinstance(value, str):
        exact = _EXACT_TOKEN_RE.match(value)
        if exact:
            key = exact.group(1)
            if key not in values:
                raise ValueError(f"Missing workflow placeholder value for '{{{{{key}}}}}'")
            return values[key]

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                raise ValueError(f"Missing workflow placeholder value for '{{{{{key}}}}}'")
            return str(values[key])

        return _INLINE_TOKEN_RE.sub(_replace, value)

    if isinstance(value, list):
        return [_substitute_value(item, values) for item in value]
    if isinstance(value, dict):
        return {k: _substitute_value(v, values) for k, v in value.items()}
    return value


def _rewire_references(workflow: dict[str, Any], old_ref: list[Any], new_ref: Any) -> None:
    """Replace all node input references matching old_ref with new_ref."""
    for node in workflow.values():
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, val in list(inputs.items()):
            if val == old_ref:
                inputs[key] = copy.deepcopy(new_ref)


def _prune_disabled_loras(workflow: dict[str, Any]) -> None:
    """Bypass and remove LoraLoader nodes when lora_name is empty or strength is zero."""
    to_remove: list[str] = []
    for node_id, node in list(workflow.items()):
        if node.get("class_type") != "LoraLoader":
            continue
        inputs = node.get("inputs", {})
        lora_name = str(inputs.get("lora_name", "")).strip()
        strength = float(inputs.get("strength_model", 0.0))
        if not lora_name or strength == 0.0:
            _rewire_references(workflow, [node_id, 0], inputs["model"])
            _rewire_references(workflow, [node_id, 1], inputs["clip"])
            to_remove.append(node_id)
    for node_id in to_remove:
        workflow.pop(node_id, None)


# IPAdapter_plus v2 replaced the legacy "IPAdapterApply" node with "IPAdapterAdvanced"; prune either.
_IPADAPTER_APPLY_NODES: frozenset[str] = frozenset({"IPAdapterAdvanced", "IPAdapterApply"})


def _prune_disabled_ipadapters(workflow: dict[str, Any]) -> None:
    """Bypass and remove the IPAdapter apply node and its loader nodes when no image is given."""
    to_remove: set[str] = set()
    for node_id, node in list(workflow.items()):
        if node.get("class_type") not in _IPADAPTER_APPLY_NODES:
            continue
        inputs = node.get("inputs", {})
        weight = float(inputs.get("weight", 0.0))
        image_ref = inputs.get("image")
        image_name = ""
        if isinstance(image_ref, list) and image_ref:
            img_node = workflow.get(str(image_ref[0]), {})
            image_name = str(img_node.get("inputs", {}).get("image", "")).strip()
        if not image_name or weight == 0.0:
            _rewire_references(workflow, [node_id, 0], inputs["model"])
            to_remove.add(node_id)
            for dep_key in ("ipadapter", "clip_vision", "image"):
                dep_ref = inputs.get(dep_key)
                if isinstance(dep_ref, list) and dep_ref:
                    to_remove.add(str(dep_ref[0]))
    for node_id in to_remove:
        workflow.pop(node_id, None)


def render_workflow(
    template: Mapping[str, Any],
    params: Mapping[str, Any],
    *,
    prune_optional: bool = True,
) -> dict[str, Any]:
    """Fill {{PLACEHOLDER}} tokens in a ComfyUI workflow template.

    Merges ``DEFAULT_WORKFLOW_PARAMS`` with ``params`` (case-insensitive keys
    are normalized to uppercase). When ``prune_optional`` is True, disabled
    LoRA and IPAdapter nodes are bypassed and removed so ComfyUI does not fail
    on empty filenames.
    """
    merged: dict[str, Any] = dict(DEFAULT_WORKFLOW_PARAMS)
    for key, val in params.items():
        if val is not None:
            merged[key.upper()] = val

    rendered: dict[str, Any] = _substitute_value(copy.deepcopy(dict(template)), merged)

    if prune_optional:
        _prune_disabled_loras(rendered)
        _prune_disabled_ipadapters(rendered)

    return rendered
