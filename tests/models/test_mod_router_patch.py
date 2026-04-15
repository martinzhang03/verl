import types

import torch
import torch.nn as nn

from verl.models.transformers.mod_router import RoutedLayer
from verl.models.transformers.monkey_patch import apply_mod_router_patch


class _DummyLayer(nn.Module):
    def __init__(self, delta: float):
        super().__init__()
        self.delta = float(delta)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return (hidden_states + self.delta,)


class _DummyInner(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(delta=i + 1) for i in range(n_layers)])


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int, hidden_size: int):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=int(hidden_size))
        self.model = _DummyInner(n_layers=n_layers)


def test_apply_mod_router_patch_wraps_one_middle_layer_and_gates_tokenwise():
    torch.manual_seed(0)

    model = _DummyModel(n_layers=6, hidden_size=8)
    apply_mod_router_patch(model=model, enable_mod_router=True)

    routed_layers = [i for i, layer in enumerate(model.model.layers) if isinstance(layer, RoutedLayer)]
    assert routed_layers == [3]

    x = torch.randn(2, 5, 8)
    out = model.model.layers[3](x)[0]
    assert out.shape == x.shape

    gate = model.model.layers[3].last_gate
    assert gate is not None
    assert gate.shape == (2, 5, 1)
    assert torch.all(gate >= 0.0)
    assert torch.all(gate <= 1.0)

