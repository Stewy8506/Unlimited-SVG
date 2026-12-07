"""Memory-efficient chunked global attention patch for DeepSeek-OCR / Unlimited-SVG SAM encoder.

At 2048x2048 input resolution, `mlx_vlm.models.deepseekocr.sam.Attention` builds a
(B, 12, 16384, 16384) relative-position bias tensor (~6–12 GB). Because MLX is lazy,
chunking MUST call `mx.eval()` on each chunk (and between global-attention blocks) so
Metal executes and frees each chunk's temporary bias buffer before allocating the next.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
_APPLIED = False


def apply(query_chunk_size: int = 256) -> bool:
    """Patch `mlx_vlm.models.deepseekocr.sam.Attention` and `SAMEncoder` for low-VRAM 2048px."""
    global _APPLIED
    if _APPLIED:
        return True

    try:
        import mlx.core as mx
        from mlx_vlm.models.deepseekocr import sam as ds_sam
    except Exception as exc:
        logger.info("Skipping SAM chunked attention patch (module not found): %s", exc)
        return False

    attn_cls = getattr(ds_sam, "Attention", None)
    add_decomposed_rel_pos = getattr(ds_sam, "add_decomposed_rel_pos", None)
    if attn_cls is None or add_decomposed_rel_pos is None:
        logger.info("Skipping SAM chunked attention patch (SAM Attention not found).")
        return False

    orig_call = attn_cls.__call__

    def _chunked_call(self, x):
        B, H, W, _ = x.shape
        seq_len = H * W

        # Only chunk large global-attention layers (e.g. 128x128 = 16384 tokens at 2048px).
        if seq_len <= query_chunk_size * 2 or not getattr(self, "use_rel_pos", False):
            return orig_call(self, x)

        qkv = (
            self.qkv(x)
            .reshape(B, seq_len, 3, self.num_heads, -1)
            .transpose(2, 0, 3, 1, 4)
        )
        qkv_reshaped = qkv.reshape(3, B * self.num_heads, seq_len, -1)
        q, k, v = qkv_reshaped[0], qkv_reshaped[1], qkv_reshaped[2]

        rel_h, rel_w = add_decomposed_rel_pos(
            q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
        )

        q = q.reshape(B, self.num_heads, seq_len, -1)
        k = k.reshape(B, self.num_heads, seq_len, -1)
        v = v.reshape(B, self.num_heads, seq_len, -1)

        rel_h = rel_h.reshape(B, self.num_heads, seq_len, H, 1)
        rel_w = rel_w.reshape(B, self.num_heads, seq_len, 1, W)

        # Materialize Q, K, V, and decomposed rel_pos once before looping
        mx.eval(q, k, v, rel_h, rel_w)

        out_chunks = []
        for start in range(0, seq_len, query_chunk_size):
            end = min(start + query_chunk_size, seq_len)
            attn_bias = (
                rel_h[:, :, start:end, :, :] + rel_w[:, :, start:end, :, :]
            ).reshape(B, self.num_heads, end - start, seq_len)
            chunk_out = mx.fast.scaled_dot_product_attention(
                q[:, :, start:end, :], k, v, scale=self.scale, mask=attn_bias
            )
            # CRITICAL: evaluate each chunk immediately so Metal frees attn_bias
            # before allocating the next chunk's bias tensor.
            mx.eval(chunk_out)
            out_chunks.append(chunk_out)

        out = mx.concatenate(out_chunks, axis=2)
        out = (
            out.reshape(B, self.num_heads, H, W, -1)
            .transpose(0, 2, 3, 1, 4)
            .reshape(B, H, W, -1)
        )
        out = self.proj(out)
        mx.eval(out)
        return out

    attn_cls.__call__ = _chunked_call

    # Also evaluate between SAM transformer blocks so Metal doesn't fuse all 12
    # 128x128 blocks into one giant command buffer.
    sam_encoder_cls = getattr(ds_sam, "SAMEncoder", None)
    if sam_encoder_cls is not None:
        orig_encoder_call = sam_encoder_cls.__call__

        def _eval_encoder_call(self, x):
            x = self.patch_embed(x)
            if self.use_abs_pos:
                x = x + ds_sam.get_abs_pos_sam(self.pos_embed, x.shape[1])
            mx.eval(x)
            for blk in self.blocks:
                x = blk(x)
                mx.eval(x)
            for n in self.neck:
                x = n(x)
            x = self.net_2(x)
            x = self.net_3(x)
            mx.eval(x)
            return x

        sam_encoder_cls.__call__ = _eval_encoder_call

    _APPLIED = True
    logger.info("Applied eager-chunked SAM attention patch (chunk_size=%d).", query_chunk_size)
    return True
