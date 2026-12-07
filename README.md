# Unlimited-SVG Local Studio

A local Apple Silicon (`mlx-vlm`) workbench and CLI for [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) with live SVG streaming, multi-take auto-continuation, KV-cache reuse, and region-level detail compositing.

## Features

- **Exact 2048 × 2048 un-tiled pipeline**: Applies EXIF orientation, converts embedded Display P3/ICC profiles to sRGB, composites alpha onto white, pads onto a `(127, 127, 127)` gray 2048 × 2048 canvas with bicubic resampling, and sends the raw `<image> SVG:` prompt with `cropping=False` and `inference_mode=False`.
- **16 GB Apple Silicon safe**: Patches `mlx_vlm.models.deepseekocr.sam.Attention` with eager 256-query chunked attention (`sam_chunked_attention.py`) and keeps the 2048 px vision encoder in `bfloat16` on `< 20 GB` Macs (automatically switching to `float32` on 24 GB+ Macs, or set `UNLIMITED_SVG_FP32_VISION=1`).
- **Auto-continue takes + KV cache reuse**: Chains takes automatically until `</svg>` closes (capped safely inside the 32,768-token context window) while reusing `mlx-vlm`'s `PromptCacheState` across takes and refinements.
- **Browser Studio UI (`static/index.html`)**:
  - Full-window drag & drop, clipboard paste (`⌘V`), and click-to-browse
  - Switchable **Preview**, **Code** (editable with smart auto-scroll), **Split**, and **Replay** modes
  - **Refine / Add Detail +** with one-click **Undo**
  - **Region Detail** drag-select pass (crops any region to a fresh 2048² pass and composites it back inside a clipped `<g transform="...">` layer)
  - **Crop Aspect** (rewrites `viewBox` to the original aspect ratio and strips gray padding) and **Minify** on Copy/Download
  - **Enhance low-res edges** toggle for `< 1024px` uploads
  - Auto-discovers local MLX models in `~/.lmstudio/models` (or `LMSTUDIO_MODELS_DIR`), plus an optional LM Studio `/v1/completions` backend toggle

## Setup

```zsh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Optional `.svg` terminal shortcut (`~/.zshrc`)

```zsh
.svg() {
  "/path/to/Unlimited SVG/.venv/bin/python" "/path/to/Unlimited SVG/studio.py" "$@"
}
```

## Usage

**Web Studio:**
```zsh
.venv/bin/python studio.py
# Or auto-load and vectorize an image immediately:
.venv/bin/python studio.py path/to/image.png --temp 0.6
```

**CLI:**
```zsh
.venv/bin/python run_svg.py path/to/image.png --out output.svg
.venv/bin/python run_svg.py photo.jpg --temp 0.6 --take-tokens 12288 --auto-continue
```

### Recommended Temperature Settings (Baidu)
- **`0` – `0.3`**: Diagrams, CAD, charts, logos, and UI
- **`0.5` – `0.8`**: Photos, portraits, and natural scenes

## License

MIT
