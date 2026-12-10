# comic-gen

[![CI](https://github.com/Hawuawu/comic-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/Hawuawu/comic-gen/actions/workflows/ci.yml)
[![Security](https://github.com/Hawuawu/comic-gen/actions/workflows/security.yml/badge.svg)](https://github.com/Hawuawu/comic-gen/actions/workflows/security.yml)
[![Coverage](https://raw.githubusercontent.com/Hawuawu/comic-gen/badges/coverage.svg)](https://github.com/Hawuawu/comic-gen/actions/workflows/ci.yml)
[![Tests](https://raw.githubusercontent.com/Hawuawu/comic-gen/badges/tests.svg)](https://github.com/Hawuawu/comic-gen/actions/workflows/ci.yml)

Local AI comic-page generation pipeline for an RTX 4090 running [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with SDXL / Illustrious-class checkpoints. Claude writes the story, breaks it into structured panel specs, and drives local image generation through an MCP server — while Pillow assembles the final bordered comic page with speech bubbles, thought bubbles, and narration captions.

No model weights are vendored in this repository. All inference stays 100% local on your GPU.

## Architecture

```text
Claude Desktop ──(MCP stdio)──▶ mcp_server.py
                                      │
page_spec.json ──(CLI)────────▶ generate_page.py ──▶ comic_gen/ (models, workflow, layout, bubbles)
                                      │
                                comfy_client.py ──(HTTP + WebSocket)──▶ ComfyUI (127.0.0.1:8188)
```

| File | Role |
|---|---|
| `comfy_client.py` | ComfyUI API client (`POST /prompt`, WebSocket progress, `/history` polling, `/view` download, `/upload/image`) + CLI |
| `workflows/txt2img_panel.json` | Parameterized Illustrious/SDXL txt2img workflow with optional LoRA and IPAdapter slots |
| `workflows/controlnet_panel.json` | ControlNet variant (OpenPose / Lineart) with the same optional LoRA and IPAdapter slots |
| `generate_page.py` | CLI that renders every panel from a JSON page spec, saves per-panel PNGs, and assembles `page.png` |
| `mcp_server.py` | MCP server (`generate_panel`, `generate_page`) for Claude Desktop |
| `page_spec.example.json` | Example 4-panel page spec showing layout grid, tags, character ref, ControlNet, and dialogue |

---

## 1. Install ComfyUI (RTX 4090)

1. Install **Python 3.12–3.14** (ComfyUI's supported range) and **Git**.
2. Clone ComfyUI and install PyTorch with CUDA. ComfyUI requires a **cu130 or newer** PyTorch build on RTX 20-series and later GPUs — check [`docs/installation.md`](https://github.com/comfyanonymous/ComfyUI/blob/master/docs/installation.md) for the current index URL:
   ```bash
   git clone https://github.com/comfyanonymous/ComfyUI.git
   cd ComfyUI
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   # .venv\Scripts\Activate.ps1

   pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130
   pip install -r requirements.txt
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect: True
   ```

   > **No `python3-venv` / no sudo?** Fresh Ubuntu (incl. WSL2 Ubuntu 26.04) ships without `ensurepip`, so `python -m venv` fails. Either run `sudo apt update && sudo apt install -y python3-venv`, or use [uv](https://docs.astral.sh/uv/), which installs to `~/.local/bin` without root:
   > ```bash
   > curl -LsSf https://astral.sh/uv/install.sh | sh
   > uv venv .venv
   > uv pip install --python .venv/bin/python torch torchvision torchaudio \
   >   --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
   > uv pip install --python .venv/bin/python -r requirements.txt
   > ```
3. Start ComfyUI on localhost:
   ```bash
   python main.py --listen 127.0.0.1 --port 8188
   ```

> **WSL2 Ubuntu tip:** Install the standard NVIDIA driver on **Windows** (do not install a Linux GPU driver inside WSL) and verify GPU passthrough with `nvidia-smi` inside Ubuntu. Keep `ComfyUI/` and `comic-gen/` on the Linux filesystem (e.g. `~/ComfyUI`, `~/comic-gen`), not under `/mnt/c/`, so multi-GB checkpoints load at full NVMe speed.

---

## 2. Recommended Checkpoints (Illustrious-XL / NoobAI-XL)

The bundled workflows target **SDXL-architecture** checkpoints. Illustrious-XL, NoobAI-XL and their fine-tunes respond well to Danbooru-style tags with `CLIP skip = -2`, `Euler a`, `25–30 steps`, `CFG 5.5–7.0` at native ~1MP sizes (`832x1216`, `1344x768`, `1024x1024`). On an RTX 4090 a 28-step 1MP panel takes roughly 15–20 s; a 16 GB laptop 4090 handles them comfortably.

- **Community fine-tunes (recommended for comics)** — actively maintained Illustrious/NoobAI mixes give cleaner, more finished rendering than the base models out of the box. Tested with this repo: **JANKU (Illustrious + NoobAI + RouWei) v7.77** (`janku_v7777.safetensors`, ~6.5 GB). Other well-maintained options: *Cat Tower (ChenkinNoob)*, *WAI-illustrious* family.
- **Illustrious-XL (official base)** — best base for training or stacking LoRAs. The Civitai page only lists v0.1; newer official releases are announced at [illustrious-xl.ai](https://www.illustrious-xl.ai/).
- **NoobAI-XL (EPS / V-Pred)** — knows more niche franchise/character tags; for V-Pred builds, enable ModelSamplingDiscrete `v_prediction` in a custom workflow.

Because these models were trained on Danbooru tags, many franchise races/characters work with tags alone (e.g. `night elf (warcraft)`); add a matching **Illustrious-base LoRA** only where tags fall short. Pony and SD 1.5 LoRAs are not compatible.

> **Not supported by the bundled workflows:** non-SDXL architectures (DiT-based models such as Illustrious Z, Anima, Flux-class, Krea). They need their own workflow JSON.

### Downloading from Civitai without a browser

Create an API key at **Civitai → Settings → API Keys**, then look up the file via the public API and download with the key in a header (never in the URL or shell history if you can avoid it):

```bash
mkdir -p ~/.config/civitai && (umask 077; read -rs -p "Civitai API key: " k; printf '%s' "$k" > ~/.config/civitai/token)
# Find a version's download URL + SHA256:
curl -s https://civitai.com/api/v1/model-versions/<versionId> | python3 -c \
  'import json,sys; f=[x for x in json.load(sys.stdin)["files"] if x.get("primary")][0]; print(f["downloadUrl"], f["hashes"]["SHA256"])'
curl -fL -H "Authorization: Bearer $(cat ~/.config/civitai/token)" \
  -o ~/ComfyUI/models/checkpoints/<name>.safetensors '<downloadUrl>'
sha256sum ~/ComfyUI/models/checkpoints/<name>.safetensors   # compare with the API hash
```

Download `.safetensors` only; never load untrusted `.ckpt`/pickle files.

---

## 3. Required Custom Nodes

Install into `ComfyUI/custom_nodes/` (either via [ComfyUI-Manager](https://github.com/ltdrdata/ComfyUI-Manager) or `git clone`), then restart ComfyUI:

```bash
cd ComfyUI/custom_nodes

# Character consistency via IPAdapter (provides IPAdapterModelLoader, IPAdapterAdvanced)
git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git

# Optional preprocessors for generating lineart / OpenPose ControlNet guides
git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
pip install -r comfyui_controlnet_aux/requirements.txt
```

> **Which IP-Adapter?** For Illustrious/NoobAI checkpoints (the recommended ones) use **NOOB-IPA-MARK1** with the **CLIP-ViT-bigG** encoder — these are the defaults. The generic SDXL `ip-adapter-plus_sdxl_vit-h` + ViT-H pair "fries" these models (neon, posterized colors) even at weight 0.2–0.35. If you use a base-SDXL checkpoint instead, set `character_ref.model` / `character_ref.clip_vision` per panel. Good `character_ref.weight` range with NOOB-IPA: **0.5–0.7** (higher starts copying the reference's pose and background).
>
> IPAdapter applies to the whole panel, so a `character_ref` keeps **one** character consistent; in two-character panels it bleeds the reference onto both.

> Note: Panels without `lora` or `character_ref` automatically have those nodes pruned from the submitted graph, so basic txt2img panels work even before you install IPAdapter.

---

## 4. Model Placement

Place downloaded `.safetensors` files in the matching `ComfyUI/models/` subdirectories:

```text
ComfyUI/models/
├── checkpoints/
│   ├── janku_v7777.safetensors                    # or any Illustrious/NoobAI SDXL checkpoint
│   └── illustriousXL_v01.safetensors
├── loras/
│   └── comic_ink_xl.safetensors                  # optional style / character LoRAs
├── clip_vision/
│   └── CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors   # h94/IP-Adapter sdxl_models/image_encoder/model.safetensors, renamed
├── ipadapter/
│   └── noob_ipa_mark1.safetensors                       # NOOB-IPA-MARK1 (Civitai model 1000401, by the NoobAI team)
└── controlnet/
    ├── controlnet-openpose-sdxl.safetensors      # e.g. xinsir/controlnet-openpose-sdxl-1.0
    └── controlnet-lineart-sdxl.safetensors       # e.g. xinsir/controlnet-union-sdxl-1.0
```

---

## 5. Install and Run `comic-gen`

```bash
git clone https://github.com/Hawuawu/comic-gen.git
cd comic-gen
python3 -m venv .venv              # or `uv venv .venv` if python3-venv is missing (see §1)
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Verify ComfyUI connectivity

```bash
python comfy_client.py --check
# Or target a custom host/port:
python comfy_client.py --host 127.0.0.1 --port 8188 --check
```

You can also configure connection settings via environment variables: `COMFYUI_HOST`, `COMFYUI_PORT`, `COMFYUI_URL`, and `COMFYUI_TIMEOUT`.

### Generate a single panel from a workflow template

```bash
python comfy_client.py \
  --workflow txt2img_panel \
  --param CHECKPOINT=illustriousXL_v01.safetensors \
  --param PROMPT="masterpiece, best quality, 1girl, rooftop, rain, neon lights" \
  --param SEED=1001 \
  --output output/
```

### Generate a full comic page

Validate a spec and inspect the rendered workflows without calling ComfyUI:

```bash
python generate_page.py page_spec.example.json --dry-run
```

Render all panels and assemble `output/page.png` plus `output/panel_01.png` ... `output/panel_04.png`:

```bash
python generate_page.py page_spec.example.json \
  --output-dir output/page_01 \
  --font /mnt/c/Windows/Fonts/comicbd.ttf   # or any Linux .ttf, e.g. /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
```

---

### Fixing details with inpaint passes

Text-to-image often gets small but crucial details wrong (a prop on the wrong character, an extra creature). Add `inpaint` passes to a panel: after the base render, each pass repaints only one region and pastes it back.

```json
"inpaint": [
  { "region": [0.25, 0.78, 0.47, 1.0], "tags": ["no humans", "panther paw wearing a fluffy white cat slipper"], "denoise": 1.0 },
  { "mask": "masks/panel_04_head.png", "tags": ["anger vein"], "denoise": 0.6, "grow": 8, "seed": 7 }
]
```

- `region` is `[x0, y0, x1, y1]` as fractions of the panel; or give `mask`, an image whose white pixels are repainted (path relative to the spec).
- `tags` describe only what belongs **inside** the region (page `style_tags` are prepended). Leave out background words like `cobblestones` when adding an object, or the model just paints more background.
- `denoise`: `1.0` to add/replace an object, `0.5–0.8` to adjust what's there. `grow` (px) expands the mask for blending.
- The untouched render is kept as `<panel_id>_base.png`. `--dry-run` lists each pass as `<panel_id>:inpaintN`.
- Passes don't use `character_ref`; repeat the character's appearance tags.

## 6. Claude Desktop MCP Configuration

Add the following entry to your `claude_desktop_config.json`:

- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

### Windows Claude Desktop + WSL2 Ubuntu (recommended on WSL)

Claude Desktop runs on Windows, so launch the MCP server inside Ubuntu via `wsl.exe` (passing env vars through `env` because Windows `env` blocks are not forwarded into WSL by default):

```json
{
  "mcpServers": {
    "comic-gen": {
      "command": "wsl.exe",
      "args": [
        "-d", "Ubuntu",
        "--",
        "env",
        "COMFYUI_HOST=127.0.0.1",
        "COMFYUI_PORT=8188",
        "COMFYUI_OUTPUT_DIR=/home/<your-user>/comic-output",
        "/home/<your-user>/comic-gen/.venv/bin/python",
        "/home/<your-user>/comic-gen/mcp_server.py"
      ]
    }
  }
}
```

> **WSL2 networking:**
> - If **both ComfyUI and `comic-gen` run in WSL2 Ubuntu**, `COMFYUI_HOST=127.0.0.1` works out of the box (and `http://127.0.0.1:8188` is also reachable from your Windows browser).
> - If **ComfyUI runs natively on Windows** while `comic-gen` runs in WSL2, start ComfyUI with `--listen 0.0.0.0` and either enable `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig` (to keep `127.0.0.1`) or set `COMFYUI_HOST` to your Windows host IP (`ip route show | awk '/default/ {print $3}'`).
> - Generated images saved inside WSL are browsable in Windows Explorer at `\\wsl.localhost\Ubuntu\home\<your-user>\comic-output` (or set `COMFYUI_OUTPUT_DIR=/mnt/c/Users/<WinUser>/Pictures/comics`).

### Native Linux / macOS / Windows

```json
{
  "mcpServers": {
    "comic-gen": {
      "command": "/absolute/path/to/comic-gen/.venv/bin/python",
      "args": ["/absolute/path/to/comic-gen/mcp_server.py"],
      "env": {
        "COMFYUI_HOST": "127.0.0.1",
        "COMFYUI_PORT": "8188",
        "COMFYUI_OUTPUT_DIR": "/absolute/path/to/comic-output"
      }
    }
  }
}
```

> On native Windows (without WSL), point `"command"` to `C:\\path\\to\\comic-gen\\.venv\\Scripts\\python.exe`.

Restart Claude Desktop. Claude will have access to two tools:

- **`generate_panel(spec, output_dir?)`** — generate and optionally letter a single panel for rapid visual iteration.
- **`generate_page(spec, output_dir?, font?)`** — generate all panels in a page spec, save each panel PNG, and assemble the final bordered `page.png` with dialogue bubbles and captions.

---

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy
pytest
```

## License

MIT — see [LICENSE](LICENSE).
