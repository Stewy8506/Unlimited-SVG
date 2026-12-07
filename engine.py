"""Inference engines for Unlimited-SVG with multi-take auto-continuation.

Supports:
1. Direct MLX (`mlx-vlm`) — guaranteed 2048x2048 un-tiled global view (`cropping=False`)
   and exact raw `<image> SVG:` prompt with zero chat-template wrapping.
2. LM Studio headless `/v1/completions` server — optional fallback when keeping weights
   loaded inside LM Studio on port 1234 with Manual/Raw prompt template.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Generator

import httpx

import sam_chunked_attention
from preprocess import (
    INPUT_RESOLUTION,
    extract_svg,
    image_path_to_data_uri,
    is_complete_svg,
    trim_to_svg_start,
)

RAW_PROMPT_PREFIX = "<image> SVG:"
DEFAULT_MAX_TOTAL_TOKENS = 30000
DEFAULT_TAKE_TOKENS = 12288  # Matches HF Space "Auto · ~12k"
MAX_TAKES = 10

_SVG_CLOSE_RE = re.compile(r"</svg>", re.IGNORECASE)


def _trim_after_svg_close(text: str) -> tuple[str, bool]:
    """If </svg> is present, return text truncated right after </svg> and True."""
    match = _SVG_CLOSE_RE.search(text)
    if not match:
        return text, False
    return text[: match.end()], True


def _total_ram_gb() -> float:
    import os

    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except Exception:
        return 16.0


def _cast_vision_and_projector_to_float32(model) -> list[str]:
    """Cast vision encoder and projector submodules to float32 when RAM >= 20 GB."""
    import os
    import mlx.core as mx

    # On 16 GB Macs, keeping the 2048px vision encoder in bfloat16 avoids Metal OOM.
    # Set UNLIMITED_SVG_FP32_VISION=1 to force float32 even on 16 GB machines.
    force_fp32 = os.environ.get("UNLIMITED_SVG_FP32_VISION", "").strip() == "1"
    if not force_fp32 and _total_ram_gb() < 20.0:
        return []

    casted: list[str] = []
    target_attrs = (
        "sam_model",
        "vision_model",
        "vision_tower",
        "projector",
        "mm_projector",
        "multi_modal_projector",
        "image_newline",
        "view_separator",
    )

    def _try_cast(owner, attr_name: str, prefix: str = "") -> None:
        sub = getattr(owner, attr_name, None)
        if sub is None:
            return
        label = f"{prefix}{attr_name}"
        if hasattr(sub, "set_dtype"):
            sub.set_dtype(mx.float32)
            casted.append(label)
        elif isinstance(sub, mx.array) and sub.dtype != mx.float32:
            setattr(owner, attr_name, sub.astype(mx.float32))
            casted.append(label)

    for attr in target_attrs:
        _try_cast(model, attr)

    inner = getattr(model, "model", None)
    if inner is not None:
        for attr in target_attrs:
            _try_cast(inner, attr, prefix="model.")

    mx.eval(model.parameters())
    return casted


def _clear_mlx_cache() -> None:
    """Release cached MLX Metal buffers between takes/runs to prevent swap slowdowns."""
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


class MLXUnlimitedSVGEngine:
    """Direct Apple Silicon MLX runner using mlx-vlm with cached model weights & KV prompt cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_model_id: str | None = None
        self._model = None
        self._processor = None
        self._cache_key: tuple[str, str] | None = None
        self._prompt_cache_state = None

    def ensure_loaded(self, model_path_or_repo: str):
        with self._lock:
            if self._loaded_model_id == model_path_or_repo and self._model is not None:
                return self._model, self._processor

            sam_chunked_attention.apply(query_chunk_size=256)
            from mlx_vlm import load

            model, processor = load(model_path_or_repo)
            _cast_vision_and_projector_to_float32(model)
            _clear_mlx_cache()
            self._model = model
            self._processor = processor
            self._loaded_model_id = model_path_or_repo
            self._cache_key = None
            self._prompt_cache_state = None
            return model, processor

    def _get_prompt_cache_state(self, model_path_or_repo: str, image_path: str):
        """Return a persistent PromptCacheState for (model, image), resetting when image changes."""
        key = (model_path_or_repo, image_path)
        if self._cache_key == key and self._prompt_cache_state is not None:
            return self._prompt_cache_state
        try:
            from mlx_vlm.generate.common import PromptCacheState

            self._prompt_cache_state = PromptCacheState()
            self._cache_key = key
            _clear_mlx_cache()
            return self._prompt_cache_state
        except Exception:
            return None

    def stream_vectorize(
        self,
        model_path_or_repo: str,
        prepared_image_path: str | Path,
        temperature: float = 0.0,
        take_tokens: int = DEFAULT_TAKE_TOKENS,
        auto_continue: bool = True,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
        partial_svg: str = "",
        starting_take: int = 1,
        stop_event: threading.Event | None = None,
    ) -> Generator[dict, None, None]:
        """Stream SVG tokens across one or more takes with KV-cache reuse between takes."""
        yield {"type": "status", "message": f"Loading MLX model: {Path(model_path_or_repo).name}…"}
        model, processor = self.ensure_loaded(model_path_or_repo)

        from mlx_vlm import stream_generate

        image_str = str(prepared_image_path)
        prompt_cache_state = self._get_prompt_cache_state(model_path_or_repo, image_str)

        accumulated = partial_svg or ""
        total_gen_tokens = 0
        take_num = starting_take
        t_all = time.perf_counter()
        stopped = False

        # Unlimited-SVG total context window is 32,768 tokens (1,057 vision + prompt + SVG).
        context_limit = 32768
        vision_and_overhead = 1057 + 16
        safety_margin = 64

        while take_num <= starting_take + MAX_TAKES - 1:
            if stop_event and stop_event.is_set():
                stopped = True
                break

            remaining_total = max_total_tokens - total_gen_tokens
            if remaining_total <= 0:
                break

            # Measure exact prefix token count so Refine / multi-take never overflows 32,768.
            prefix_tokens = (
                len(processor.tokenizer.encode(accumulated, add_special_tokens=False))
                if accumulated
                else 0
            )
            ctx_remaining = context_limit - safety_margin - vision_and_overhead - prefix_tokens
            if ctx_remaining < 64:
                yield {
                    "type": "status",
                    "message": f"Context full ({prefix_tokens + vision_and_overhead:,} / {context_limit:,} tok) — cannot extend further.",
                }
                break

            budget = min(take_tokens, remaining_total, ctx_remaining)
            prompt = f"{RAW_PROMPT_PREFIX}{accumulated}"

            yield {
                "type": "take_start",
                "take": take_num,
                "budget": budget,
                "resumed": bool(accumulated),
            }

            t_take = time.perf_counter()
            take_gen_tokens = 0
            take_text_parts: list[str] = []
            closed_in_take = False
            cached_tok = 0

            gen_kwargs = {
                "image": [image_str],
                # Mandatory Unlimited-SVG un-tiled 2048x2048 global view:
                "image_size": INPUT_RESOLUTION,
                "base_size": INPUT_RESOLUTION,
                "cropping": False,
                # Keep the exact raw prompt without dropping the final token:
                "inference_mode": False,
                "max_tokens": budget,
                "temperature": temperature,
            }
            if prompt_cache_state is not None:
                gen_kwargs["prompt_cache_state"] = prompt_cache_state

            for chunk in stream_generate(model, processor, prompt, **gen_kwargs):
                if stop_event and stop_event.is_set():
                    stopped = True
                    break

                if cached_tok == 0:
                    cached_tok = int(getattr(chunk, "cached_tokens", 0) or 0)

                delta = chunk.text or ""
                if not delta:
                    continue

                take_gen_tokens += 1
                total_gen_tokens += 1
                take_text_parts.append(delta)
                accumulated += delta

                # Check if </svg> just completed
                trimmed, found_close = _trim_after_svg_close(accumulated)
                if found_close:
                    excess = len(accumulated) - len(trimmed)
                    if excess > 0:
                        delta = delta[:-excess] if excess < len(delta) else ""
                    accumulated = trimmed
                    closed_in_take = True

                elapsed_take = max(time.perf_counter() - t_take, 1e-6)
                tok_s = take_gen_tokens / elapsed_take

                if delta:
                    yield {
                        "type": "delta",
                        "text": delta,
                        "take": take_num,
                        "take_tokens": take_gen_tokens,
                        "total_tokens": total_gen_tokens,
                        "cached_tokens": cached_tok,
                        "tok_s": round(tok_s, 1),
                    }

                if closed_in_take:
                    break

            _clear_mlx_cache()
            complete = is_complete_svg(accumulated)
            yield {
                "type": "take_end",
                "take": take_num,
                "take_tokens": take_gen_tokens,
                "total_tokens": total_gen_tokens,
                "cached_tokens": cached_tok,
                "complete": complete,
                "stopped": stopped,
            }

            if stopped or complete:
                break

            # If the model produced nothing at all, stop to avoid an infinite loop.
            if take_gen_tokens == 0:
                break

            # If auto-continue is disabled, pause after this take so the user can continue manually.
            if not auto_continue:
                break

            take_num += 1

        complete = is_complete_svg(accumulated)
        svg_final = extract_svg(accumulated) if complete else trim_to_svg_start(accumulated)
        can_continue = (
            not complete
            and not stopped
            and total_gen_tokens < max_total_tokens
            and len(accumulated) > 0
        )

        yield {
            "type": "done",
            "complete": complete,
            "can_continue": can_continue,
            "stopped": stopped,
            "takes": take_num,
            "total_tokens": total_gen_tokens,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
            "svg": svg_final or accumulated,
            "raw": accumulated,
        }


class LMStudioCompletionsEngine:
    """Optional fallback that hits LM Studio's raw /v1/completions endpoint on port 1234."""

    def __init__(self, base_url: str = "http://127.0.0.1:1234") -> None:
        self.base_url = base_url.rstrip("/")

    def check_status(self) -> dict:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/v1/models")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("id") for m in data.get("data", []) if m.get("id")]
                return {"online": True, "models": models, "base_url": self.base_url}
        except Exception as exc:
            return {"online": False, "models": [], "base_url": self.base_url, "error": str(exc)}

    def stream_vectorize(
        self,
        model_id: str,
        prepared_image_path: str | Path,
        temperature: float = 0.0,
        take_tokens: int = DEFAULT_TAKE_TOKENS,
        auto_continue: bool = True,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
        partial_svg: str = "",
        starting_take: int = 1,
        stop_event: threading.Event | None = None,
    ) -> Generator[dict, None, None]:
        """Stream from LM Studio /v1/completions with raw prompt and auto-continue takes."""
        data_uri = image_path_to_data_uri(prepared_image_path, mime="image/png")
        accumulated = partial_svg or ""
        total_gen_tokens = 0
        take_num = starting_take
        t_all = time.perf_counter()
        stopped = False

        yield {
            "type": "status",
            "message": f"Connecting to LM Studio raw /v1/completions ({self.base_url})…",
        }

        while take_num <= starting_take + MAX_TAKES - 1:
            if stop_event and stop_event.is_set():
                stopped = True
                break

            remaining_total = max_total_tokens - total_gen_tokens
            if remaining_total <= 0:
                break

            budget = min(take_tokens, remaining_total)
            prompt = f"{RAW_PROMPT_PREFIX}{accumulated}"

            yield {
                "type": "take_start",
                "take": take_num,
                "budget": budget,
                "resumed": bool(accumulated),
            }

            payload = {
                "model": model_id,
                "prompt": prompt,
                "images": [data_uri],
                "temperature": temperature,
                "max_tokens": budget,
                "stream": True,
                "stop": ["</svg>"],
            }

            t_take = time.perf_counter()
            take_gen_tokens = 0
            closed_in_take = False

            with httpx.Client(timeout=None) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/v1/completions",
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if stop_event and stop_event.is_set():
                            stopped = True
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        raw_data = line[5:].strip()
                        if raw_data == "[DONE]":
                            break
                        try:
                            event = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue

                        choice = (event.get("choices") or [{}])[0]
                        delta = choice.get("text") or ""
                        finish_reason = choice.get("finish_reason")

                        if delta:
                            take_gen_tokens += 1
                            total_gen_tokens += 1
                            accumulated += delta

                            trimmed, found_close = _trim_after_svg_close(accumulated)
                            if found_close:
                                accumulated = trimmed
                                closed_in_take = True

                            elapsed_take = max(time.perf_counter() - t_take, 1e-6)
                            yield {
                                "type": "delta",
                                "text": delta,
                                "take": take_num,
                                "take_tokens": take_gen_tokens,
                                "total_tokens": total_gen_tokens,
                                "tok_s": round(take_gen_tokens / elapsed_take, 1),
                            }

                        if finish_reason == "stop" and "<svg" in accumulated.lower() and not is_complete_svg(accumulated):
                            # LM Studio strips the stop sequence `</svg>` when stopping on it; restore it.
                            accumulated += "</svg>"
                            yield {
                                "type": "delta",
                                "text": "</svg>",
                                "take": take_num,
                                "take_tokens": take_gen_tokens,
                                "total_tokens": total_gen_tokens,
                                "tok_s": round(
                                    take_gen_tokens / max(time.perf_counter() - t_take, 1e-6), 1
                                ),
                            }
                            closed_in_take = True

                        if closed_in_take:
                            break

            complete = is_complete_svg(accumulated)
            yield {
                "type": "take_end",
                "take": take_num,
                "take_tokens": take_gen_tokens,
                "total_tokens": total_gen_tokens,
                "complete": complete,
                "stopped": stopped,
            }

            if stopped or complete or take_gen_tokens == 0 or not auto_continue:
                break

            take_num += 1

        complete = is_complete_svg(accumulated)
        svg_final = extract_svg(accumulated) if complete else trim_to_svg_start(accumulated)
        can_continue = (
            not complete
            and not stopped
            and total_gen_tokens < max_total_tokens
            and len(accumulated) > 0
        )

        yield {
            "type": "done",
            "complete": complete,
            "can_continue": can_continue,
            "stopped": stopped,
            "takes": take_num,
            "total_tokens": total_gen_tokens,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
            "svg": svg_final or accumulated,
            "raw": accumulated,
        }
