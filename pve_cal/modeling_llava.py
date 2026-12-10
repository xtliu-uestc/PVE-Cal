from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch
from PIL import Image


@dataclass
class LlavaComponents:
    tokenizer: object
    model: object
    image_processor: object
    model_name: str
    context_length: int
    device: str


@dataclass
class PreparedInputs:
    input_ids: torch.Tensor
    image_tensor: torch.Tensor
    image_start: int
    image_count: int


def load_llava(
    model_path: str,
    *,
    model_base: str | None = None,
    device: str = "cuda",
    attn_implementation: str = "sdpa",
) -> LlavaComponents:
    """Load LLaVA-1.5 through the official LLaVA model builder."""
    if not Path(model_path).is_dir():
        raise ValueError("model_path must be a local model directory")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init

    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_length = load_pretrained_model(
        model_path,
        model_base,
        model_name,
        attn_implementation=attn_implementation,
    )
    model.to(device=device)
    model.eval()
    return LlavaComponents(
        tokenizer=tokenizer,
        model=model,
        image_processor=image_processor,
        model_name=model_name,
        context_length=context_length,
        device=device,
    )


def prepare_inputs(
    components: LlavaComponents,
    image: Image.Image,
    prompt: str,
    *,
    conversation_mode: str,
) -> PreparedInputs:
    from llava.constants import (
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    model = components.model
    if model.config.mm_use_im_start_end:
        question = (
            DEFAULT_IM_START_TOKEN
            + DEFAULT_IMAGE_TOKEN
            + DEFAULT_IM_END_TOKEN
            + "\n"
            + prompt
        )
    else:
        question = DEFAULT_IMAGE_TOKEN + "\n" + prompt
    conversation = conv_templates[conversation_mode].copy()
    conversation.append_message(conversation.roles[0], question)
    conversation.append_message(conversation.roles[1], None)
    prompt_text = conversation.get_prompt()

    input_ids = tokenizer_image_token(
        prompt_text,
        components.tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(components.device)
    image_tensor = process_images(
        [image], components.image_processor, model.config
    )[0].unsqueeze(0)
    image_tensor = image_tensor.to(
        device=components.device, dtype=torch.float16, non_blocking=True
    )
    _, image_positions = torch.where(input_ids == IMAGE_TOKEN_INDEX)
    image_start = int(image_positions[0].item())
    image_count = int(getattr(model.get_vision_tower(), "num_patches", 576))
    return PreparedInputs(input_ids, image_tensor, image_start, image_count)
