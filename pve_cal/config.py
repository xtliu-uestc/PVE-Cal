from __future__ import annotations

from dataclasses import dataclass


def parse_layer_spec(spec: str) -> tuple[int, ...]:
    layers: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"invalid layer range: {part}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(part))
    if not layers:
        raise ValueError("at least one support layer is required")
    return tuple(sorted(set(layers)))


@dataclass(frozen=True)
class PVECalConfig:
    support_layers: tuple[int, ...] = tuple(range(16, 25))
    apply_layers: tuple[int, ...] | None = None
    tau: float = 0.5
    beta: float = 2.5

    def __post_init__(self) -> None:
        if not self.support_layers:
            raise ValueError("support_layers cannot be empty")
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.beta < 0:
            raise ValueError("beta must be non-negative")
