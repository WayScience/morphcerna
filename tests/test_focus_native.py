"""Native focus head optimization on a small learnable fixture."""

from copy import deepcopy

import numpy as np
import torch

from experiments.focus_native import adapt_head
from experiments.pointer_tuning import _outputs


class TinyHead(torch.nn.Module):
    """Use the same query/key scoring structure as the native head."""

    def __init__(self) -> None:
        super().__init__()
        self.q = torch.nn.Linear(1, 1, bias=False)
        self.k = torch.nn.Linear(1, 1, bias=False)
        self.scale = self.temperature = 1.0
        with torch.no_grad():
            self.q.weight.fill_(1.0)
            self.k.weight.fill_(-0.01)


def test_adaptation_updates_native_weights_without_changing_reference() -> None:
    original = TinyHead()
    candidate = deepcopy(original)
    x = torch.tensor([[[1.0], [-2.0], [2.0]]])
    target = torch.tensor([1])
    mass = torch.ones(1)
    initial = _outputs(original, {"image_qc": x})["image_qc"]
    adapt_head(candidate, x, target, mass, anchor=0.0, steps=20, lr=0.01)
    final = _outputs(candidate, {"image_qc": x})["image_qc"]
    assert final.argmax(axis=1).item() == target.item()
    assert not torch.equal(candidate.k.weight, original.k.weight)
    np.testing.assert_array_equal(
        _outputs(original, {"image_qc": x})["image_qc"], initial
    )
