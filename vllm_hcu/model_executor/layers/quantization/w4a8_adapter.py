from __future__ import annotations

import torch


def int4_bytes_to_offset_words(weight: torch.Tensor) -> torch.Tensor:
    """Convert [E,N,K/2] packed signed-nibble bytes to [E,N,K/8] words."""
    if weight.dtype != torch.int8 or weight.ndim not in (2, 3):
        raise ValueError("expected int8 [N,K/2] or [E,N,K/2] weights")
    raw = weight.contiguous().view(torch.uint8)
    low = (raw & 0x0F).to(torch.int32) + 8
    high = (raw >> 4).to(torch.int32) + 8
    nibbles = torch.stack((low, high), dim=-1).reshape(*raw.shape[:-1], -1)
    if nibbles.shape[-1] % 8:
        raise ValueError("packed K must be divisible by 8 int4 values")
    words = torch.zeros((*nibbles.shape[:-1], nibbles.shape[-1] // 8), dtype=torch.int32, device=weight.device)
    for index in range(8):
        words |= nibbles[..., index::8] << (index * 4)
    return words


def quantize_token_int8_with_scale(x: torch.Tensor, scale: torch.Tensor):
    scale_2d = scale.reshape(x.size(0), 1).float().clamp_min(1e-12)
    quant = torch.round(x.float() / scale_2d).clamp(-127, 127).to(torch.int8)
    return quant, scale_2d


def aligned_expert_offsets(expert_ids: torch.Tensor, experts: int, alignment: int = 256) -> torch.Tensor:
    ids = expert_ids.to(torch.int64)
    valid = ids[ids >= 0]
    counts = torch.bincount(valid, minlength=experts)
    aligned = ((counts + alignment - 1) // alignment) * alignment
    return torch.cat((torch.zeros(1, device=expert_ids.device, dtype=torch.int64), aligned.cumsum(0))).to(torch.int32)


def aligned_expert_offsets_from_counts(
    counts: torch.Tensor, alignment: int = 256
) -> torch.Tensor:
    counts = counts.reshape(-1).to(dtype=torch.int64)
    aligned = ((counts + alignment - 1) // alignment) * alignment
    return torch.cat(
        (torch.zeros(1, device=counts.device, dtype=torch.int64), aligned.cumsum(0))
    ).to(torch.int32)
