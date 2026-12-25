"""An image package beside an mlx-beam of an older release."""

import importlib
import sys

import mlx_beam_vision
import pytest

from mlx_beam import modalities
from mlx_beam.chat_formats import mistral_common


def test_an_older_mlx_beam_is_named_with_what_to_do(monkeypatch):
    """pip leaves it as it is when only this package is updated. It logs why a
    provider did not load, so the import itself has to say it, and not the name
    of the first thing that an older one does not have."""
    monkeypatch.delattr(modalities.Frontend, "encode")
    monkeypatch.delattr(mistral_common, "image_encoder")
    for name in ("contract", "frontend", "provider"):
        monkeypatch.delitem(sys.modules, f"mlx_beam_vision.{name}", raising=False)
        monkeypatch.delattr(mlx_beam_vision, name, raising=False)
    with pytest.raises(ImportError) as exc:
        importlib.import_module("mlx_beam_vision.provider")
    assert "is too old for mlx-beam-vision" in str(exc.value)
    assert "pip install -U mlx-beam mlx-beam-vision" in str(exc.value)
