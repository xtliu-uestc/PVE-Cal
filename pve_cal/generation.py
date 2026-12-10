from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from .attention import install_visual_bias_patch
from .config import PVECalConfig
from .modeling_llava import LlavaComponents, prepare_inputs
from .visual_support import build_centered_bias, estimate_visual_support


class PVECalGenerator:
    """Run baseline or PVE-CAL generation with a LLaVA-1.5 model."""

    def __init__(self, components: LlavaComponents, config: PVECalConfig) -> None:
        self.components = components
        self.config = config
        backbone = (
            components.model.get_model()
            if hasattr(components.model, "get_model")
            else components.model.model
        )
        layer_count = len(backbone.layers)
        invalid_support = [
            layer for layer in config.support_layers if layer < 0 or layer >= layer_count
        ]
        if invalid_support:
            raise ValueError(
                f"support_layers outside the model range 0-{layer_count - 1}: "
                f"{invalid_support}"
            )
        if config.apply_layers is not None:
            invalid_apply = [
                layer
                for layer in config.apply_layers
                if layer < 0 or layer >= layer_count
            ]
            if invalid_apply:
                raise ValueError(
                    f"apply_layers outside the model range 0-{layer_count - 1}: "
                    f"{invalid_apply}"
                )
        self.controller = install_visual_bias_patch(components.model)

    def _prefill(self, input_ids: torch.Tensor, image_tensor: torch.Tensor):
        with torch.inference_mode():
            outputs = self.components.model(
                input_ids=input_ids,
                images=image_tensor,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
        next_token = outputs.logits[:, -1].argmax(dim=-1, keepdim=True)
        return outputs, next_token

    def _probe(
        self,
        next_token: torch.Tensor,
        image_tensor: torch.Tensor,
        past_key_values,
    ):
        if hasattr(past_key_values, "get_seq_length"):
            past_length = int(past_key_values.get_seq_length())
        else:
            past_length = int(past_key_values[-1][0].shape[-2])
        attention_mask = torch.ones(
            (next_token.shape[0], past_length + 1),
            dtype=torch.long,
            device=next_token.device,
        )
        with torch.inference_mode():
            return self.components.model(
                input_ids=next_token,
                images=image_tensor,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        method: str = "pve_cal",
        conversation_mode: str = "llava_v1",
        max_new_tokens: int = 64,
    ) -> tuple[str, dict[str, Any]]:
        if method not in {"baseline", "pve_cal"}:
            raise ValueError("method must be baseline or pve_cal")
        prepared = prepare_inputs(
            self.components,
            image,
            prompt,
            conversation_mode=conversation_mode,
        )
        metadata: dict[str, Any] = {
            "method": method,
            "image_start": prepared.image_start,
            "image_count": prepared.image_count,
        }
        self.controller.clear()

        if method == "pve_cal":
            prefill, next_token = self._prefill(
                prepared.input_ids, prepared.image_tensor
            )
            probe = self._probe(
                next_token,
                prepared.image_tensor,
                prefill.past_key_values,
            )
            support = estimate_visual_support(
                prefill.hidden_states,
                probe.hidden_states,
                image_start=prepared.image_start,
                image_count=prepared.image_count,
                layers=self.config.support_layers,
                tau=self.config.tau,
            )
            bias, bias_stats = build_centered_bias(
                support, beta=self.config.beta
            )
            expanded_prompt_length = (
                prepared.input_ids.shape[1] - 1 + prepared.image_count
            )
            self.controller.configure(
                image_start=prepared.image_start,
                bias=bias,
                query_start=expanded_prompt_length - 1,
                apply_layers=self.config.apply_layers,
            )
            metadata.update(
                {
                    "support_layers": list(self.config.support_layers),
                    "apply_layers": (
                        None
                        if self.config.apply_layers is None
                        else list(self.config.apply_layers)
                    ),
                    "tau": self.config.tau,
                    "beta": self.config.beta,
                    "visual_support_first10": support[:10].tolist(),
                    "bias": bias_stats,
                }
            )

        try:
            with torch.inference_mode():
                output_ids = self.components.model.generate(
                    prepared.input_ids,
                    images=prepared.image_tensor,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                )
            generated_ids = output_ids[:, prepared.input_ids.shape[1] :]
            text = self.components.tokenizer.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0].strip()
            metadata["attention_bias"] = self.controller.snapshot()
            metadata["answer_text"] = text
            return text, metadata
        finally:
            self.controller.clear()
