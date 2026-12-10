from __future__ import annotations

from typing import Sequence

import torch


def estimate_visual_support(
    prefill_hidden_states: Sequence[torch.Tensor],
    probe_hidden_states: Sequence[torch.Tensor],
    *,
    image_start: int,
    image_count: int,
    layers: Sequence[int],
    tau: float,
) -> torch.Tensor:
    """Estimate a probability distribution over visual tokens.

    Hugging Face hidden-state tuples include the embedding output at index 0,
    so decoder layer l is read from hidden-state index l + 1.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    if image_count <= 0:
        raise ValueError("image_count must be positive")

    image_end = image_start + image_count
    layer_support: list[torch.Tensor] = []
    max_layer = min(len(prefill_hidden_states), len(probe_hidden_states)) - 2
    for layer in layers:
        layer = int(layer)
        if layer < 0 or layer > max_layer:
            raise ValueError(
                f"support layer {layer} is outside the available range 0-{max_layer}"
            )
        hidden_index = layer + 1
        visual = prefill_hidden_states[hidden_index][0, image_start:image_end].float()
        token = probe_hidden_states[hidden_index][0, -1].float()
        visual = torch.nn.functional.normalize(visual, dim=-1)
        token = torch.nn.functional.normalize(token, dim=-1)
        similarity = visual @ token
        layer_support.append(torch.softmax(similarity / tau, dim=0))

    if not layer_support:
        raise ValueError("layers cannot be empty")
    return torch.stack(layer_support).mean(dim=0).detach().cpu()


def build_centered_bias(
    support: torch.Tensor,
    *,
    beta: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Convert visual support into a zero-centered, max-normalized bias."""
    support = support.detach().float().cpu().flatten()
    if support.numel() == 0:
        raise ValueError("support cannot be empty")
    if beta < 0:
        raise ValueError("beta must be non-negative")

    centered = support - support.mean()
    direction = centered / centered.abs().max().clamp_min(eps)
    direction = direction - direction.mean()
    bias = float(beta) * direction
    return bias, {
        "visual_token_count": int(support.numel()),
        "support_min": float(support.min().item()),
        "support_max": float(support.max().item()),
        "support_mean": float(support.mean().item()),
        "support_sum": float(support.sum().item()),
        "bias_min": float(bias.min().item()),
        "bias_max": float(bias.max().item()),
        "bias_mean": float(bias.mean().item()),
        "positive_count": int((bias > 0).sum().item()),
        "negative_count": int((bias < 0).sum().item()),
    }
