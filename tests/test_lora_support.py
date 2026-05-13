"""Tests for MERaLiON2 LoRA support in vLLM."""
import pytest
import vllm
from packaging.version import Version

from vllm_plugin_meralion2 import register
from vllm.model_executor.models.interfaces import SupportsLoRA


# Register the plugin before tests
register()


def _get_model_cls():
    """Resolve the MERaLiON2 model class for the current vLLM version."""
    current = Version(vllm.__version__)
    if current >= Version("0.10.0"):
        from vllm_plugin_meralion2.vllm010 import MERaLiON2ForConditionalGeneration
    else:
        from vllm_plugin_meralion2.vllm085 import MERaLiON2ForConditionalGeneration
    return MERaLiON2ForConditionalGeneration


class TestLoRASupport:
    """Test that LoRA support is correctly wired into MERaLiON2."""

    def test_supports_lora_flag(self):
        """Model class must have supports_lora = True."""
        cls = _get_model_cls()
        assert getattr(cls, "supports_lora", False) is True

    def test_is_subclass_of_supports_lora(self):
        """Model class must have SupportsLoRA in its MRO."""
        cls = _get_model_cls()
        assert SupportsLoRA in cls.__mro__

    def test_packed_modules_mapping_exists(self):
        """packed_modules_mapping must be defined on the model class."""
        cls = _get_model_cls()
        mapping = getattr(cls, "packed_modules_mapping", None)
        assert mapping is not None
        assert isinstance(mapping, dict)
        assert len(mapping) > 0

    def test_packed_modules_mapping_qkv(self):
        """qkv_proj must map to q_proj, k_proj, v_proj (Gemma2 layout)."""
        cls = _get_model_cls()
        mapping = cls.packed_modules_mapping
        assert "qkv_proj" in mapping
        assert sorted(mapping["qkv_proj"]) == ["k_proj", "q_proj", "v_proj"]

    def test_packed_modules_mapping_gate_up(self):
        """gate_up_proj must map to gate_proj, up_proj (Gemma2 layout)."""
        cls = _get_model_cls()
        mapping = cls.packed_modules_mapping
        assert "gate_up_proj" in mapping
        assert sorted(mapping["gate_up_proj"]) == ["gate_proj", "up_proj"]

    def test_embedding_modules_default(self):
        """embedding_modules should default to empty dict."""
        cls = _get_model_cls()
        assert getattr(cls, "embedding_modules", None) == {}

    def test_embedding_padding_modules_default(self):
        """embedding_padding_modules should default to empty list."""
        cls = _get_model_cls()
        assert getattr(cls, "embedding_padding_modules", None) == []

    def test_vllm010_inherits_lora_support(self):
        """vllm010 adapter must inherit LoRA support from vllm085."""
        from vllm_plugin_meralion2.vllm085 import (
            MERaLiON2ForConditionalGeneration as Cls085,
        )
        from vllm_plugin_meralion2.vllm010 import (
            MERaLiON2ForConditionalGeneration as Cls010,
        )
        # 010 inherits from 085
        assert issubclass(Cls010, Cls085)
        # Both have SupportsLoRA in MRO
        assert SupportsLoRA in Cls085.__mro__
        assert SupportsLoRA in Cls010.__mro__
        # Both have the same packed_modules_mapping
        assert Cls010.packed_modules_mapping == Cls085.packed_modules_mapping

    def test_lora_target_modules_match_gemma2(self):
        """LoRA target modules must cover all Gemma2 linear projections."""
        cls = _get_model_cls()
        mapping = cls.packed_modules_mapping
        # Flatten all packed module targets
        all_targets = set()
        for packed_targets in mapping.values():
            all_targets.update(packed_targets)
        # Must include the standard Gemma2 attention + MLP projections
        expected = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}
        assert expected.issubset(all_targets)
