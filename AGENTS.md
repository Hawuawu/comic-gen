# AGENTS.md — driving and developing comic-gen

This repository is a local AI comic-page generation pipeline backed by **ComfyUI** (SDXL / Illustrious-XL / NoobAI-XL on an RTX 4090). You use it in one of two roles:

1. **Authoring comic pages** — writing a story, turning it into a structured page spec, and driving image generation via MCP (`mcp_server.py`) or CLI (`generate_page.py`).
2. **Changing this tool** — modifying the client, workflows, Pillow layout/bubble renderer, or MCP server.

---

## Authoring comic pages

### Workflow

1. **Check connectivity first** (CLI) before running a multi-panel page:
   ```bash
   python comfy_client.py --check
   ```
   If ComfyUI is unreachable, stop and ask the user to start it (`python main.py --listen 127.0.0.1 --port 8188`) or confirm `COMFYUI_HOST` / `COMFYUI_PORT`.
2. **Design the page before generating pixels**: agree on characters, visual style tags, panel count (typically 3–6 panels per page), row layout, and dialogue.
3. **Iterate on hero panels first** with MCP `generate_panel(spec)` to lock in character appearance, lighting, and seeds before committing to a full page. Save a clean character portrait and reuse it via `character_ref` (IPAdapter) on subsequent panels.
4. **Validate specs with `--dry-run`** before queuing a full page from the CLI:
   ```bash
   python generate_page.py my_page.json --dry-run
   ```
5. **Render the full page** via MCP `generate_page(spec)` or CLI:
   ```bash
   python generate_page.py my_page.json -o output/page_01 --font /path/to/comic.ttf
   ```
   This writes `panel_01.png`, `panel_02.png`, ... and the assembled bordered `page.png`.

### Page spec schema

Full working example: [`page_spec.example.json`](page_spec.example.json).

```json
{
  "title": "Episode 1 — Page 1",
  "checkpoint": "illustriousXL_v01.safetensors",
  "negative_prompt": "lowres, bad anatomy, bad hands, text, worst quality, low quality, blurry",
  "style_tags": ["masterpiece", "best quality", "comic style", "clean lineart"],
  "font": null,
  "font_size": 28,
  "layout": {
    "rows": [[0], [1, 2], [3]],
    "page_width": 1600,
    "page_height": 2200,
    "gutter": 24,
    "margin": 40,
    "border_width": 4
  },
  "panels": [
    {
      "id": "panel_01",
      "tags": ["1girl", "short black hair", "yellow rain jacket", "rooftop", "night"],
      "shot": "wide establishing shot from above, dramatic backlighting",
      "seed": 1001,
      "steps": 28,
      "cfg": 6.5,
      "width": 1344,
      "height": 768,
      "lora": { "name": "comic_ink_xl.safetensors", "strength": 0.7 },
      "character_ref": { "image": "refs/akira.png", "weight": 0.65 },
      "controlnet": {
        "image": "guides/pose_01.png",
        "model": "controlnet-openpose-sdxl.safetensors",
        "strength": 0.75
      },
      "dialogue": [
        { "type": "caption", "text": "SECTOR 9 — 02:14 AM.", "position": "top-left" },
        { "type": "speech", "speaker": "Akira", "text": "He's late.", "position": "bottom-right" }
      ]
    }
  ]
}
```

### Prompting & consistency guidelines (Illustrious-XL / NoobAI-XL)

- **Use Danbooru-style tags in `tags` and camera/lighting in `shot`.** `PanelSpec.build_prompt()` concatenates `style_tags` + `panel.tags` + `panel.shot` with commas.
- **Keep `style_tags` shared at the page level** so line weight, shading, and palette stay cohesive across panels.
- **Match panel `width` x `height` to its layout cell aspect ratio** (using native ~1MP SDXL buckets: `1344x768` for wide banners, `832x1216` or `832x1024` for tall panels, `1024x1024` for square cells). `assemble_page()` center-crops with `ImageOps.fit`, so mismatched aspect ratios will crop subjects.
- **Keep characters consistent** by repeating exact appearance tags (`short black hair`, `yellow rain jacket`) in every panel and attaching `character_ref` (`weight` `0.55–0.70`) once you have a reference image.
- **Use `controlnet` only when you have a real OpenPose or lineart guide image** on disk (relative to the spec file or absolute) or already inside `ComfyUI/input/`. Do not invent guide filenames that do not exist.
- **Prefer built-in Danbooru tags over LoRAs for franchise subjects** (e.g. `night elf (warcraft)`, `purple skin`, `long pointy ears`); Illustrious/NoobAI already know many of them. Only reach for a LoRA (Illustrious base; Pony/SD 1.5 LoRAs are incompatible) when tags fall short, and include its trigger word in `tags`.
- **One LoRA per panel**: the workflows have a single `LoraLoader` slot. In multi-character panels, apply the LoRA for the subject tags can't capture and lower its `strength` (~0.6) so it doesn't bleed onto the other character.
- **Check which checkpoints are actually installed** (`ComfyUI/models/checkpoints/`) before writing `"checkpoint"`; don't assume the example's `illustriousXL_v01.safetensors` exists.
- **Fix details with `inpaint` passes instead of re-rolling seeds** (see README "Fixing details with inpaint passes"). Render the base, overlay a 10% grid on `<panel_id>.png` to read off fractional coordinates, then add a `region` pass. Use `denoise: 1.0` to add or swap an object and `no humans` (plus a panel `negative_prompt` with `human, person`) when repainting an animal's body parts.
- **Keep one character per panel when possible**: IPAdapter `character_ref` applies to the whole panel, so two-character shots drift. Put the second character off-panel (a caption or bubble) or add them with an inpaint pass.
- **Never bake dialogue into the image prompt.** Keep `"text"` in `negative_prompt` and put all spoken lines, thoughts, and narration in `panel.dialogue` so Pillow renders crisp, readable lettering.

### Dialogue & lettering rules

- Valid `type` values: `"speech"`, `"thought"`, `"caption"`.
- Valid `position` values: `"top-left"`, `"top-center"`, `"top-right"`, `"bottom-left"`, `"bottom-center"`, `"bottom-right"`.
- Keep each bubble concise (ideally under ~12 words / 1–2 short sentences) so bubbles never obscure faces.
- Place bubbles in corners away from the panel's focal point; avoid stacking more than 2 bubbles in the same corner.
- Use `"caption"` for time/location stamps and narration (omit `speaker` on captions).

### MCP tools

When driving the pipeline from Claude Desktop via `mcp_server.py`:

- `generate_panel(spec, output_dir?)` — renders a single panel PNG (with dialogue if provided) and returns `{"ok": true, "panel_id", "path", "width", "height", "seed"}` or `{"ok": false, "error"}`.
- `generate_page(spec, output_dir?, font?)` — renders all panels and assembles `page.png`, returning `{"ok": true, "title", "page_path", "panel_paths", "panel_count"}` or `{"ok": false, "error"}`.
- Always inspect `"ok"` before assuming generation succeeded; surface `"error"` directly to the user if ComfyUI is down or a checkpoint/custom node is missing.
- **WSL2 Ubuntu paths:** when `mcp_server.py` runs inside WSL2 Ubuntu (launched from Windows Claude Desktop via `wsl.exe`), pass Linux paths for `output_dir`, `character_ref.image`, `controlnet.image`, and `font` (Windows fonts are available under `/mnt/c/Windows/Fonts/`, e.g. `/mnt/c/Windows/Fonts/comicbd.ttf`).

---

## Changing this tool

### Repository layout

- `comfy_client.py` — ComfyUI HTTP + WebSocket client (`POST /prompt`, `/ws`, `/history`, `/view`, `/upload/image`) and CLI.
- `generate_page.py` — Page generation orchestrator and CLI (`--dry-run`, `--font`, `--output-dir`).
- `mcp_server.py` — `MCPServer` stdio server exposing `generate_panel` and `generate_page`.
- `comic_gen/models.py` — Typed frozen dataclasses (`DialogueItem`, `LoraSpec`, `CharacterRefSpec`, `ControlNetSpec`, `PanelSpec`, `LayoutSpec`, `PageSpec`) with `.from_dict()` validation.
- `comic_gen/workflow.py` — Loads `workflows/*.json`, fills `{{PLACEHOLDER}}` tokens (preserving numeric types on exact matches), and prunes/rewires disabled `LoraLoader` and `IPAdapterApply` nodes.
- `comic_gen/layout.py` — Computes grid rects and assembles bordered comic pages with Pillow.
- `comic_gen/bubbles.py` — Loads fonts, wraps text, and renders speech/thought/caption boxes.
- `workflows/txt2img_panel.json` & `workflows/controlnet_panel.json` — Valid JSON ComfyUI API templates using `"{{TOKEN}}"` strings.
- `tests/` — Unit tests covering all modules without requiring a live GPU/ComfyUI server.

### Standards and quality gates

Python 3.11+, enforced in CI (`.github/workflows/ci.yml`, `.github/workflows/security.yml`) and `.pre-commit-config.yaml`:

```bash
pip install -e ".[dev]"
ruff check .                # E/F/W/I/B/UP/S(bandit)/C90(max-complexity 10)/PLR(max-args 6)/SIM/RET/PIE/D(pep257)/ANN
ruff format --check .
mypy                        # strict mode across comic_gen/ and top-level modules
pytest                      # >= 90% coverage gate
```

- **Keep workflow JSON files valid JSON on disk**: always quote `"{{PLACEHOLDER}}"` tokens so editors and CI can parse them before substitution.
- **Keep optional-node pruning intact**: if you add or renumber nodes in `workflows/*.json`, verify `_prune_disabled_loras` and `_prune_disabled_ipadapters` in `comic_gen/workflow.py` and update `tests/test_workflow.py`.
- **Keep `mcp_server.py` testable via dependency injection**: pass `client_factory` and `default_output_dir` into `create_server(...)` instead of relying on global state.
- **Pin GitHub Actions** in `.github/workflows/*.yml` to full commit SHAs with a `# vN` comment (enforced by Semgrep `p/github-actions`).
- **Never vendor model weights** or commit generated `.png` outputs.
