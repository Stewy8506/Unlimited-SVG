#!/usr/bin/env python3
"""CLI runner for Unlimited-SVG with 2048x2048 un-tiled preprocessing and auto-continue takes.

Examples:
    # Auto-detects Unlimited-SVG MLX weights in /Users/anv./.lmstudio/models
    .venv/bin/python run_svg.py input.png --out output.svg

    # Photo with higher temperature and explicit take size
    .venv/bin/python run_svg.py photo.jpg --temp 0.6 --take-tokens 12288 --auto-continue

    # Test against LM Studio's raw /v1/completions server
    .venv/bin/python run_svg.py input.png --backend lmstudio --model unlimited-svg
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from engine import (
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_TAKE_TOKENS,
    LMStudioCompletionsEngine,
    MLXUnlimitedSVGEngine,
)
from model_discovery import (
    DEFAULT_LMSTUDIO_MODELS_DIR,
    discover_lmstudio_models,
    find_default_mlx_model,
)
from preprocess import extract_svg, prepare_image_to_path, validate_svg_xml


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Convert an image to clean, raw SVG using Unlimited-SVG (MLX or LM Studio)."
    )
    ap.add_argument("image", help="Path to input image (PNG, JPG, WEBP).")
    ap.add_argument("--out", "-o", default="output.svg", help="Output SVG path (default: output.svg).")
    ap.add_argument(
        "--backend",
        choices=["mlx", "lmstudio"],
        default="mlx",
        help="Inference backend: direct 'mlx' (recommended) or 'lmstudio' raw /v1/completions.",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Local MLX model folder, HF repo ID, or LM Studio model ID. "
        "If omitted in mlx mode, auto-discovers Unlimited-SVG in ~/.lmstudio/models.",
    )
    ap.add_argument(
        "--models-dir",
        default=str(DEFAULT_LMSTUDIO_MODELS_DIR),
        help=f"LM Studio models directory to scan (default: {DEFAULT_LMSTUDIO_MODELS_DIR}).",
    )
    ap.add_argument(
        "--lmstudio-url",
        default="http://127.0.0.1:1234",
        help="LM Studio server base URL (default: http://127.0.0.1:1234).",
    )
    ap.add_argument(
        "--temp",
        "--temperature",
        dest="temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0–0.3 for diagrams/CAD/logos, 0.5–0.8 for photos).",
    )
    ap.add_argument(
        "--take-tokens",
        type=int,
        default=DEFAULT_TAKE_TOKENS,
        help=f"Max new tokens per take (default: {DEFAULT_TAKE_TOKENS}, matching HF Space Auto ~12k).",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOKENS,
        help=f"Total token ceiling across all takes (default: {DEFAULT_MAX_TOTAL_TOKENS}).",
    )
    ap.add_argument(
        "--auto-continue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically chain continuation takes until </svg> is emitted (default: True).",
    )
    ap.add_argument(
        "--list-models",
        action="store_true",
        help="List discovered models in LM Studio's models folder and exit.",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_models:
        models = discover_lmstudio_models(args.models_dir)
        if not models:
            print(f"No models found in {args.models_dir}")
            return 0
        for m in models:
            tag = " [Unlimited-SVG]" if m.is_unlimited_svg else ""
            print(f"[{m.format.upper()}] {m.name} ({m.size_gb} GB){tag}\n  -> {m.path}")
        return 0

    src_image = Path(args.image).expanduser().resolve()
    if not src_image.exists():
        print(f"Error: input image not found: {src_image}", file=sys.stderr)
        return 1

    model = args.model
    if args.backend == "mlx" and not model:
        model = find_default_mlx_model(args.models_dir)
        if not model:
            print(
                f"No local MLX Unlimited-SVG model found in {args.models_dir}.\n"
                "Pass --model /path/to/mlx-model or --model Xylolabs/Unlimited-SVG-MLX-bf16.",
                file=sys.stderr,
            )
            return 1
        print(f"[auto] Using MLX model: {model}", file=sys.stderr)

    if args.backend == "lmstudio" and not model:
        engine_check = LMStudioCompletionsEngine(args.lmstudio_url).check_status()
        if not engine_check["online"] or not engine_check["models"]:
            print(
                f"LM Studio server at {args.lmstudio_url} is offline or has no loaded model.\n"
                "Load Unlimited-SVG in LM Studio with Manual/Raw prompt template, or pass --model.",
                file=sys.stderr,
            )
            return 1
        model = engine_check["models"][0]
        print(f"[auto] Using LM Studio loaded model: {model}", file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmpdir:
        prepared = prepare_image_to_path(src_image, Path(tmpdir) / "input_2048.png")
        print(f"[prep] Padded {src_image.name} -> 2048x2048 gray canvas (no tiling)", file=sys.stderr)

        engine = (
            MLXUnlimitedSVGEngine()
            if args.backend == "mlx"
            else LMStudioCompletionsEngine(args.lmstudio_url)
        )

        final_event = None
        for ev in engine.stream_vectorize(
            model_path_or_repo=model if args.backend == "mlx" else model,
            prepared_image_path=prepared,
            temperature=args.temperature,
            take_tokens=args.take_tokens,
            auto_continue=args.auto_continue,
            max_total_tokens=args.max_tokens,
        ) if args.backend == "mlx" else engine.stream_vectorize(
            model_id=model,
            prepared_image_path=prepared,
            temperature=args.temperature,
            take_tokens=args.take_tokens,
            auto_continue=args.auto_continue,
            max_total_tokens=args.max_tokens,
        ):
            ev_type = ev["type"]
            if ev_type == "status":
                print(f"[info] {ev['message']}", file=sys.stderr)
            elif ev_type == "take_start":
                mode = "continuing" if ev["resumed"] else "starting"
                print(
                    f"\n[take {ev['take']}] {mode} (budget: {ev['budget']} tokens)…",
                    file=sys.stderr,
                )
            elif ev_type == "delta":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif ev_type == "take_end":
                print(
                    f"\n[take {ev['take']}] done ({ev['take_tokens']} tokens, total {ev['total_tokens']})",
                    file=sys.stderr,
                )
            elif ev_type == "done":
                final_event = ev

    if not final_event:
        print("Error: generation produced no output.", file=sys.stderr)
        return 1

    out_path = Path(args.out).expanduser().resolve()
    raw_path = out_path.with_suffix(".raw.txt")
    raw_path.write_text(final_event["raw"], encoding="utf-8")

    svg_block = extract_svg(final_event["raw"])
    if svg_block:
        valid, err = validate_svg_xml(svg_block)
        out_path.write_text(svg_block, encoding="utf-8")
        status = "valid XML" if valid else f"XML warning: {err}"
        print(
            f"[done] Saved {out_path} ({len(svg_block):,} bytes, {final_event['total_tokens']} tokens, "
            f"{final_event['takes']} take(s), {final_event['elapsed_s']}s, {status})",
            file=sys.stderr,
        )
        return 0

    # Save partial SVG even if incomplete so nothing is lost
    out_path.write_text(final_event["svg"], encoding="utf-8")
    print(
        f"[warn] Incomplete SVG (missing </svg>). Partial output saved to {out_path} "
        f"and raw output to {raw_path}.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
