"""Official Unlimited-SVG 2048x2048 un-tiled image preprocessing, ICC color management, and SVG helpers."""

from __future__ import annotations

import base64
import io
import re
import uuid
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image, ImageCms, ImageFilter, ImageOps

INPUT_RESOLUTION = 2048
SVG_COORD_SIZE = 1024.0
PAD_GRAY = (127, 127, 127)

_SVG_BLOCK_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
_SVG_START_RE = re.compile(r"<svg\b", re.IGNORECASE)
_SVG_OPEN_TAG_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_SVG_CLOSE_TAG_RE = re.compile(r"</svg>\s*$", re.IGNORECASE)
_BG_RECT_RE = re.compile(
    r"^\s*<rect\b[^>]*\bwidth=['\"]?(?:1024|100%)['\"]?[^>]*\bheight=['\"]?(?:1024|100%)['\"]?[^>]*/>\s*",
    re.IGNORECASE,
)


def convert_to_srgb(image: Image.Image) -> Image.Image:
    """Convert embedded ICC profiles (e.g. macOS Display P3) to sRGB without losing alpha."""
    icc = image.info.get("icc_profile")
    if not icc:
        return image
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        srgb_profile = ImageCms.createProfile("sRGB")
        if image.mode in ("RGBA", "LA", "PA"):
            rgba = image.convert("RGBA")
            alpha = rgba.getchannel("A")
            rgb = ImageCms.profileToProfile(
                rgba.convert("RGB"), src_profile, srgb_profile, outputMode="RGB"
            )
            rgb.putalpha(alpha)
            return rgb
        return ImageCms.profileToProfile(
            image.convert("RGB"), src_profile, srgb_profile, outputMode="RGB"
        )
    except Exception:
        return image


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so alpha channels do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_canvas(
    image: Image.Image,
    size: int = INPUT_RESOLUTION,
    enhance_low_res: bool = False,
) -> tuple[Image.Image, tuple[int, int]]:
    """Resize long edge to 2048px preserving aspect ratio, centered on a gray 2048x2048 canvas.

    Also applies EXIF orientation, converts embedded Display P3/ICC profiles to sRGB,
    flattens alpha onto white, and optionally applies a gentle edge-preserving sharpen
    when upscaling low-resolution inputs (< 1024px on the long edge).
    """
    transposed = ImageOps.exif_transpose(image)
    orig_size = transposed.size
    color_fixed = convert_to_srgb(transposed)
    rgb = flatten_alpha(color_fixed)

    padded = ImageOps.pad(
        rgb,
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=PAD_GRAY,
    )

    if enhance_low_res and max(orig_size) < 1024:
        # Gentle unsharp mask after bicubic upscale to crispen soft edges without ringing
        padded = padded.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))

    return padded, orig_size


def prepare_image_to_path(
    src_path: str | Path,
    dst_path: str | Path,
    enhance_low_res: bool = False,
) -> Path:
    """Load an image from disk, pad onto the 2048x2048 gray canvas, and save as PNG."""
    dst = Path(dst_path)
    with Image.open(src_path) as img:
        prepared, _ = prepare_canvas(img, enhance_low_res=enhance_low_res)
        prepared.save(dst, format="PNG")
    return dst


def prepare_image_bytes_to_path(
    raw_bytes: bytes,
    dst_path: str | Path,
    enhance_low_res: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Load an image from bytes, pad onto the 2048x2048 gray canvas, and save as PNG."""
    dst = Path(dst_path)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        prepared, orig_size = prepare_canvas(img, enhance_low_res=enhance_low_res)
        prepared.save(dst, format="PNG")
    return dst, orig_size


def prepare_region_crop_to_path(
    canvas_2048_path: str | Path,
    crop_x: float,
    crop_y: float,
    crop_w: float,
    crop_h: float,
    dst_path: str | Path,
    enhance_low_res: bool = True,
) -> dict:
    """Crop a normalized [0, 1] box from the 2048x2048 canvas and pad onto a fresh 2048x2048 PNG.

    Returns transform metadata mapping the crop's 1024x1024 SVG coordinate space back into
    the base SVG's 1024x1024 coordinate space.
    """
    cx = max(0.0, min(0.98, float(crop_x)))
    cy = max(0.0, min(0.98, float(crop_y)))
    cw = max(0.02, min(1.0 - cx, float(crop_w)))
    ch = max(0.02, min(1.0 - cy, float(crop_h)))

    px0 = int(round(cx * INPUT_RESOLUTION))
    py0 = int(round(cy * INPUT_RESOLUTION))
    px1 = max(px0 + 16, min(INPUT_RESOLUTION, int(round((cx + cw) * INPUT_RESOLUTION))))
    py1 = max(py0 + 16, min(INPUT_RESOLUTION, int(round((cy + ch) * INPUT_RESOLUTION))))

    actual_w = px1 - px0
    actual_h = py1 - py0

    with Image.open(canvas_2048_path) as canvas:
        cropped = canvas.crop((px0, py0, px1, py1)).convert("RGB")
        padded = ImageOps.pad(
            cropped,
            (INPUT_RESOLUTION, INPUT_RESOLUTION),
            method=Image.Resampling.BICUBIC,
            color=PAD_GRAY,
        )
        if enhance_low_res and max(actual_w, actual_h) < 1024:
            padded = padded.filter(ImageFilter.UnsharpMask(radius=1.1, percent=110, threshold=3))
        padded.save(Path(dst_path), format="PNG")

    # Compute exact mapping from crop SVG (0..1024) -> base SVG (0..1024).
    # Inside the padded crop canvas, the cropped rectangle sits centered at scale:
    #   crop_scale = 1024 / max(base_w, base_h)
    base_x = (px0 / INPUT_RESOLUTION) * SVG_COORD_SIZE
    base_y = (py0 / INPUT_RESOLUTION) * SVG_COORD_SIZE
    base_w = (actual_w / INPUT_RESOLUTION) * SVG_COORD_SIZE
    base_h = (actual_h / INPUT_RESOLUTION) * SVG_COORD_SIZE

    max_dim = max(base_w, base_h)
    inv_scale = max_dim / SVG_COORD_SIZE  # crop_svg_units -> base_svg_units
    pad_x_in_crop = (SVG_COORD_SIZE - (base_w / inv_scale)) / 2.0
    pad_y_in_crop = (SVG_COORD_SIZE - (base_h / inv_scale)) / 2.0

    tx = base_x - pad_x_in_crop * inv_scale
    ty = base_y - pad_y_in_crop * inv_scale

    return {
        "clip_x": round(base_x, 2),
        "clip_y": round(base_y, 2),
        "clip_w": round(base_w, 2),
        "clip_h": round(base_h, 2),
        "tx": round(tx, 2),
        "ty": round(ty, 2),
        "scale": round(inv_scale, 6),
    }


def composite_region_svg(base_svg: str, region_svg: str, transform: dict) -> str:
    """Composite a region-detail SVG onto base_svg inside a clipped, transformed <g> layer."""
    region_block = extract_svg(region_svg) or trim_to_svg_start(region_svg)
    open_m = _SVG_OPEN_TAG_RE.search(region_block)
    if not open_m:
        return base_svg

    inner = region_block[open_m.end():]
    inner = _SVG_CLOSE_TAG_RE.sub("", inner).strip()

    # Strip full-canvas background <rect> from the region crop so it blends over the base SVG
    inner = _BG_RECT_RE.sub("", inner, count=1).strip()
    if not inner:
        return base_svg

    clip_id = f"detail-clip-{uuid.uuid4().hex[:8]}"
    layer = (
        f'\n  <defs>\n'
        f'    <clipPath id="{clip_id}">\n'
        f'      <rect x="{transform["clip_x"]}" y="{transform["clip_y"]}" '
        f'width="{transform["clip_w"]}" height="{transform["clip_h"]}"/>\n'
        f'    </clipPath>\n'
        f'  </defs>\n'
        f'  <g id="detail-layer-{clip_id}" clip-path="url(#{clip_id})">\n'
        f'    <g transform="translate({transform["tx"]}, {transform["ty"]}) scale({transform["scale"]})">\n'
        f'{inner}\n'
        f'    </g>\n'
        f'  </g>\n'
    )

    if _SVG_CLOSE_TAG_RE.search(base_svg):
        return _SVG_CLOSE_TAG_RE.sub(lambda _: layer + "</svg>", base_svg, count=1)
    return base_svg + layer + "</svg>"


def image_path_to_data_uri(path: str | Path, mime: str = "image/png") -> str:
    """Encode an image file as a base64 data URI."""
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def is_complete_svg(text: str) -> bool:
    """Return True if the generated text contains a closed <svg>...</svg> block."""
    return bool(_SVG_BLOCK_RE.search(text))


def extract_svg(text: str) -> str | None:
    """Extract the first complete <svg>...</svg> block from raw model output."""
    match = _SVG_BLOCK_RE.search(text)
    if not match:
        return None
    return match.group(0)


def validate_svg_xml(svg_text: str) -> tuple[bool, str | None]:
    """Validate whether svg_text is well-formed XML."""
    try:
        ElementTree.fromstring(svg_text)
        return True, None
    except ElementTree.ParseError as exc:
        return False, str(exc)


def trim_to_svg_start(text: str) -> str:
    """Trim any leading preamble before <svg if present."""
    match = _SVG_START_RE.search(text)
    if not match:
        return text
    return text[match.start():]
