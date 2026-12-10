"""Freeze only the shared adapter for the heads-only control."""

from experiments.kev_audit import train_adapter_tensor

NAME = "base_model.model.layers.23.self_attn.q_proj.lora_A.default.weight"


def test_freeze_control_applies_only_to_final_layer_lora() -> None:
    assert train_adapter_tensor(NAME, "finetune")
    assert not train_adapter_tensor(NAME, "heads-only")
    assert not train_adapter_tensor(NAME.replace("23", "22"), "finetune")
    assert not train_adapter_tensor(NAME.replace("lora_A.default.", ""), "finetune")
