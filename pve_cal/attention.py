from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


@dataclass
class BiasApplicationStats:
    calls: int = 0
    query_count: int = 0
    visual_key_count: int = 0


class VisualBiasController:
    """Holds one static visual-token bias for a generation request."""

    def __init__(self) -> None:
        self.clear()

    def configure(
        self,
        *,
        image_start: int,
        bias: torch.Tensor,
        query_start: int,
        apply_layers: tuple[int, ...] | None,
    ) -> None:
        bias = bias.detach().float().cpu().flatten()
        self.enabled = True
        self.image_start = int(image_start)
        self.image_end = self.image_start + int(bias.numel())
        self.query_start = int(query_start)
        self.bias = bias
        self.apply_layers = None if apply_layers is None else set(apply_layers)
        self.stats = BiasApplicationStats()

    def clear(self) -> None:
        self.enabled = False
        self.image_start = 0
        self.image_end = 0
        self.query_start = 0
        self.bias: torch.Tensor | None = None
        self.apply_layers: set[int] | None = None
        self.stats = BiasApplicationStats()

    def resolve(
        self,
        *,
        layer_index: int,
        key_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.enabled or self.bias is None:
            return None
        if self.apply_layers is not None and layer_index not in self.apply_layers:
            return None
        indices = torch.arange(self.image_start, self.image_end, device=device)
        valid = (indices >= 0) & (indices < key_count)
        if not bool(valid.any()):
            return None
        values = self.bias.to(device=device, dtype=dtype)
        return indices[valid], values[valid]

    def record(self, query_count: int, visual_key_count: int) -> None:
        self.stats.calls += 1
        self.stats.query_count += int(query_count)
        self.stats.visual_key_count += int(visual_key_count)

    def snapshot(self) -> dict[str, int]:
        return {
            "calls": self.stats.calls,
            "query_count": self.stats.query_count,
            "visual_key_count": self.stats.visual_key_count,
        }


def _output_projection(module, attention_output: torch.Tensor) -> torch.Tensor:
    if module.config.pretraining_tp > 1:
        chunks = attention_output.split(
            module.hidden_size // module.config.pretraining_tp, dim=2
        )
        weights = module.o_proj.weight.split(
            module.hidden_size // module.config.pretraining_tp, dim=1
        )
        return sum(F.linear(chunks[index], weights[index]) for index in range(len(chunks)))
    return module.o_proj(attention_output)


def _forward_with_visual_bias(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
):
    batch_size, query_length, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(
        batch_size, query_length, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    past_key_value = getattr(self, "past_key_value", past_key_value)
    cos, sin = self.rotary_emb(value_states, position_ids)
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )
    if past_key_value is not None:
        cache_kwargs = {
            "sin": sin,
            "cos": cos,
            "cache_position": cache_position,
        }
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    attention_logits = torch.matmul(
        query_states, key_states.transpose(2, 3)
    ) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attention_logits = attention_logits + attention_mask[
            :, :, :, : key_states.shape[-2]
        ]

    controller: VisualBiasController = self._pve_cal_controller
    resolved = controller.resolve(
        layer_index=self._pve_cal_layer_index,
        key_count=attention_logits.shape[-1],
        device=attention_logits.device,
        dtype=attention_logits.dtype,
    )
    if resolved is not None:
        visual_indices, visual_bias = resolved
        query_offset = max(0, attention_logits.shape[-1] - query_length)
        absolute_queries = torch.arange(
            query_offset,
            query_offset + query_length,
            device=attention_logits.device,
        )
        active = torch.nonzero(
            absolute_queries >= controller.query_start, as_tuple=False
        ).flatten()
        if active.numel() > 0:
            selected = attention_logits[
                :, :, active[:, None], visual_indices[None, :]
            ]
            attention_logits[
                :, :, active[:, None], visual_indices[None, :]
            ] = selected + visual_bias[None, None, None, :]
            controller.record(active.numel(), visual_indices.numel())

    attention_weights = torch.softmax(
        attention_logits, dim=-1, dtype=torch.float32
    ).to(query_states.dtype)
    attention_weights = F.dropout(
        attention_weights, p=self.attention_dropout, training=self.training
    )
    attention_output = torch.matmul(attention_weights, value_states)
    attention_output = attention_output.transpose(1, 2).contiguous()
    attention_output = attention_output.reshape(
        batch_size, query_length, self.hidden_size
    )
    attention_output = _output_projection(self, attention_output)
    if not output_attentions:
        attention_weights = None
    return attention_output, attention_weights, past_key_value


def install_visual_bias_patch(model) -> VisualBiasController:
    """Patch the LLaMA self-attention modules used by a LLaVA-1.5 model."""
    controller = VisualBiasController()
    backbone = model.get_model() if hasattr(model, "get_model") else model.model
    for layer_index, decoder_layer in enumerate(backbone.layers):
        attention = decoder_layer.self_attn
        if not hasattr(attention, "_pve_cal_original_forward"):
            attention._pve_cal_original_forward = attention.forward
            attention._pve_cal_controller = controller
            attention._pve_cal_layer_index = layer_index
            attention.forward = types.MethodType(
                _forward_with_visual_bias, attention
            )
    return controller
