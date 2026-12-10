"""PVE-CAL core API for LLaVA-1.5."""

import os

# LLaVA imports optional conversation templates through Transformers at import
# time. Set this before any attention-module import so release runs stay local.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from .config import PVECalConfig, parse_layer_spec

__all__ = ["PVECalConfig", "PVECalGenerator", "load_llava", "parse_layer_spec"]


def __getattr__(name: str):
    if name == "PVECalGenerator":
        from .generation import PVECalGenerator

        return PVECalGenerator
    if name == "load_llava":
        from .modeling_llava import load_llava

        return load_llava
    raise AttributeError(name)
