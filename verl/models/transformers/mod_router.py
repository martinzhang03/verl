from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModRouterConfig:
    hidden_size: int
    router_hidden_dim: int
    gate_init_bias: float = 2.0


class TokenRouterMLP(nn.Module):
    def __init__(self, config: ModRouterConfig):
        super().__init__()
        self.config = config

        self.fc1 = nn.Linear(config.hidden_size, config.router_hidden_dim, bias=True)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(config.router_hidden_dim, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.reset_parameters()
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, float(self.config.gate_init_bias))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, T, H]
        gate_logits = self.fc2(self.act(self.fc1(hidden_states)))
        return self.sigmoid(gate_logits)


class RoutedLayer(nn.Module):
    """
    Wrap a single HF transformer decoder layer with a token-level router gate.

    Soft skip rule:
      h_out = gate * layer(h_in) + (1 - gate) * h_in
    where gate is per-token in [0, 1] with shape [B, T, 1].
    """

    def __init__(self, layer: nn.Module, router: TokenRouterMLP):
        super().__init__()
        self.layer = layer
        self.router = router
        self.last_gate: Optional[torch.Tensor] = None

    def forward(self, *args: Any, **kwargs: Any):
        if "hidden_states" in kwargs:
            hidden_states = kwargs["hidden_states"]
        elif len(args) > 0:
            hidden_states = args[0]
        else:
            raise TypeError("RoutedLayer.forward expects hidden_states as first arg or keyword argument.")

        gate = self.router(hidden_states)
        self.last_gate = gate

        out = self.layer(*args, **kwargs)

        if isinstance(out, tuple):
            layer_hidden_states = out[0]
            blended = gate * layer_hidden_states + (1.0 - gate) * hidden_states
            return (blended, *out[1:])

        if torch.is_tensor(out):
            return gate * out + (1.0 - gate) * hidden_states

        # Some HF blocks may return ModelOutput-like objects; best-effort fallback.
        try:
            layer_hidden_states = out[0]
        except Exception as e:  # noqa: BLE001
            raise TypeError(f"Unsupported layer output type: {type(out).__name__}") from e

        blended = gate * layer_hidden_states + (1.0 - gate) * hidden_states
        as_tuple = tuple(out)
        return (blended, *as_tuple[1:])

