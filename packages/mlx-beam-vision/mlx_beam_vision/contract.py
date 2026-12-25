"""What this package needs of mlx-beam, checked ahead of every other import of
it: an older one fails there with the name of whatever is missing first. pip
leaves an installed mlx-beam as it is when only this package is updated."""

from __future__ import annotations

from mlx_beam_vision import __version__

from mlx_beam import __version__ as core_version
from mlx_beam.modalities import Frontend

if not hasattr(Frontend, "encode"):
    raise ImportError(
        f"mlx-beam {core_version} is too old for mlx-beam-vision {__version__}; "
        "update both: pip install -U mlx-beam mlx-beam-vision"
    )
