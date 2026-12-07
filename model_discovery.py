"""Discover locally downloaded Unlimited-SVG models inside LM Studio's models folder."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_LMSTUDIO_MODELS_DIR = Path("/Users/anv./.lmstudio/models")


@dataclass
class DiscoveredModel:
    name: str
    path: str
    format: str  # "mlx" or "gguf"
    is_unlimited_svg: bool
    size_gb: float

    def to_dict(self) -> dict:
        return asdict(self)


def _dir_size_gb(folder: Path) -> float:
    total = 0
    try:
        for item in folder.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
    except OSError:
        pass
    return round(total / (1024**3), 2)


def _matches_svg_name(text: str) -> bool:
    low = text.lower()
    return ("unlimited" in low and "svg" in low) or "unlimited-svg" in low or "unlimited_svg" in low


def discover_lmstudio_models(models_dir: str | Path | None = None) -> list[DiscoveredModel]:
    """Scan LM Studio's models directory for MLX (safetensors) and GGUF models.

    MLX Unlimited-SVG models are sorted first so they are auto-selected by default.
    """
    root = Path(
        models_dir
        or os.environ.get("LMSTUDIO_MODELS_DIR")
        or DEFAULT_LMSTUDIO_MODELS_DIR
    ).expanduser()

    if not root.exists():
        return []

    found: list[DiscoveredModel] = []
    seen_dirs: set[Path] = set()

    # 1. MLX / Safetensors directories (have config.json + at least one *.safetensors)
    try:
        for cfg in root.rglob("config.json"):
            model_dir = cfg.parent
            if model_dir in seen_dirs:
                continue
            has_safetensors = any(model_dir.glob("*.safetensors"))
            if not has_safetensors:
                continue
            seen_dirs.add(model_dir)
            rel = str(model_dir.relative_to(root))
            found.append(
                DiscoveredModel(
                    name=rel,
                    path=str(model_dir),
                    format="mlx",
                    is_unlimited_svg=_matches_svg_name(rel),
                    size_gb=_dir_size_gb(model_dir),
                )
            )
    except OSError:
        pass

    # 2. GGUF files (useful if the user wants to know they have GGUF for LM Studio server)
    try:
        for gguf in root.rglob("*.gguf"):
            if gguf.name.lower().startswith("mmproj"):
                continue
            rel = str(gguf.relative_to(root))
            try:
                size_gb = round(gguf.stat().st_size / (1024**3), 2)
            except OSError:
                size_gb = 0.0
            found.append(
                DiscoveredModel(
                    name=rel,
                    path=str(gguf),
                    format="gguf",
                    is_unlimited_svg=_matches_svg_name(rel),
                    size_gb=size_gb,
                )
            )
    except OSError:
        pass

    # Sort: MLX Unlimited-SVG (bf16 first) -> GGUF Unlimited-SVG -> other MLX -> other GGUF
    found.sort(
        key=lambda m: (
            0 if (m.is_unlimited_svg and m.format == "mlx" and "bf16" in m.name.lower()) else
            1 if (m.is_unlimited_svg and m.format == "mlx") else
            2 if m.is_unlimited_svg else
            3 if m.format == "mlx" else 4,
            m.name.lower(),
        )
    )
    return found


def find_default_mlx_model(models_dir: str | Path | None = None) -> str | None:
    """Return the best local MLX Unlimited-SVG model path, if found."""
    models = discover_lmstudio_models(models_dir)
    for m in models:
        if m.format == "mlx" and m.is_unlimited_svg:
            return m.path
    return None
