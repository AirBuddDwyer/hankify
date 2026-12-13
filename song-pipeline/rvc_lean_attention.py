#!/usr/bin/env python3
"""A memory-lean drop-in for the relative-position self-attention in RVC's voice model.

RVC's text encoder (infer/module/attentions.py, MultiHeadAttention.attention) only looks +-10 frames
around each position for its relative-position terms, but computes them by padding those 21 embeddings
out to the full sequence and building several [frames x 2*frames] tensors. That is what runs out of
VRAM first when a long stretch of vocal is converted in one pass: on a 24 GB card it caps a pass at
about 3 minutes in full precision.

lean_attention() computes the same result with the 21 offsets applied straight to the diagonals they
belong to, and the softmax done in place, so the only full-size tensor left is the attention matrix
itself. Same maths, same weights; outputs match the original to float rounding (run this file with
RVC's python to check: it compares the two on random input).

install() swaps it in; rvc_stage.py does that when "rvc_lean_attention" is on in the config.
Inference only: anything it does not cover (training mode, cross-attention, the unused proximal-bias /
block-length options) is handed back to the original method.
"""
import math

import torch
import torch.nn.functional as F

SOFTMAX_ROWS = 2048     # rows of the attention matrix soft-maxed at a time


def _offsets(window, length):
    """(offset r, row slice, column in the 2*window+1 relative table) for every diagonal in range."""
    for r in range(-window, window + 1):
        if abs(r) >= length:
            continue
        rows = slice(0, length - r) if r >= 0 else slice(-r, length)
        yield r, rows, r + window


def lean_attention(self, query, key, value, mask=None):
    b, d, t_s = key.size()
    t_t = query.size(2)
    if (self.training or self.window_size is None or t_s != t_t or self.proximal_bias
            or self.block_length is not None or torch.is_grad_enabled()):
        return self._hankify_original_attention(query, key, value, mask=mask)

    query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
    key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
    value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
    query = query / math.sqrt(self.k_channels)
    w = self.window_size

    scores = torch.matmul(query, key.transpose(-2, -1))                     # [b, h, t, t]
    rel_k = torch.matmul(query, self.emb_rel_k.unsqueeze(0).transpose(-2, -1))   # [b, h, t, 2w+1]
    for r, rows, col in _offsets(w, t_s):
        scores.diagonal(offset=r, dim1=-2, dim2=-1).add_(rel_k[:, :, rows, col])
    del rel_k
    if mask is not None:
        scores.masked_fill_(mask == 0, -1e4)
    for a in range(0, t_t, SOFTMAX_ROWS):                                   # softmax, in place
        scores[:, :, a:a + SOFTMAX_ROWS] = F.softmax(scores[:, :, a:a + SOFTMAX_ROWS], dim=-1)
    p_attn = scores

    output = torch.matmul(p_attn, value)                                    # [b, h, t, d_k]
    rel_w = p_attn.new_zeros(b, self.n_heads, t_t, 2 * w + 1)
    for r, rows, col in _offsets(w, t_s):
        rel_w[:, :, rows, col] = p_attn.diagonal(offset=r, dim1=-2, dim2=-1)
    output = output + torch.matmul(rel_w, self.emb_rel_v.unsqueeze(0))
    output = output.transpose(2, 3).contiguous().view(b, d, t_t)
    return output, p_attn


def install():
    """Patch RVC's MultiHeadAttention (RVC must already be on sys.path). Safe to call twice."""
    from infer.module import attentions
    cls = attentions.MultiHeadAttention
    if not hasattr(cls, "_hankify_original_attention"):
        cls._hankify_original_attention = cls.attention
        cls.attention = lean_attention


if __name__ == "__main__":      # equivalence check against RVC's own implementation
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hankify_config
    os.chdir(hankify_config.RVC_DIR)
    sys.path.insert(0, hankify_config.RVC_DIR)
    from infer.module import attentions

    torch.manual_seed(0)
    worst = 0.0
    with torch.no_grad():
        for length in (1, 5, 11, 12, 300, 2500):
            for heads in (1, 2):
                att = attentions.MultiHeadAttention(192, 192, heads, window_size=10).eval().double()
                x = torch.randn(1, 192, length, dtype=torch.float64)
                mask = torch.ones(1, 1, length, length, dtype=torch.float64)
                if length > 5:
                    mask[..., -3:] = 0
                q, k, v = att.conv_q(x), att.conv_k(x), att.conv_v(x)
                want, want_p = attentions.MultiHeadAttention.attention(att, q, k, v, mask=mask)
                got, got_p = lean_attention(att, q, k, v, mask=mask)
                worst = max(worst, (want - got).abs().max().item(), (want_p - got_p).abs().max().item())
    print(f"max difference from RVC's attention: {worst:.3e}")
    sys.exit(0 if worst < 1e-9 else 1)
