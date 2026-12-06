"""A Qwen4 MoE checkpoint with this package installed: claimed, refused
with its reason, and served as text - before any processor or tokenizer of
the checkpoint is loaded."""

import pytest
import transformers
from mlx_beam_vision import provider

from mlx_beam import modalities

CONFIG = {"model_type": "qwen4_moe", "vision_config": {"depth": 1}}


def test_the_family_is_known_and_not_served():
    assert provider.supports(CONFIG) and provider.family_for(CONFIG) is None
    assert "text only" in provider.unserved(CONFIG)
    # The stated reason is the refusal: nothing is asked of the trunk first.
    assert provider.needs(CONFIG) == ()
    # Without a tower in the config there is nothing to refuse.
    assert not provider.supports({"model_type": "qwen4_moe"})


def test_the_refusal_comes_before_any_code_or_tokenizer_of_the_checkpoint(
    tmp_path, monkeypatch
):
    def refuse(*args, **kwargs):
        raise AssertionError("a tokenizer or processor of the checkpoint was loaded")

    for auto in (transformers.AutoTokenizer, transformers.AutoProcessor):
        monkeypatch.setattr(auto, "from_pretrained", refuse)
    with pytest.raises(ValueError, match="qwen4_moe: .* text only"):
        provider.load(None, tmp_path, CONFIG, None, trust_remote_code=True)
    monkeypatch.setattr(modalities, "providers", lambda: [provider])
    frontend, reason = modalities.load_frontend(
        object(), tmp_path, CONFIG, None, trust_remote_code=True
    )
    assert frontend is None
    assert "qwen4_moe" in reason and "served as text only" in reason
