"""Steppe latent upscaler networks by TensorForger.

Copied from https://github.com/TensorForger/ComfyUI-Steppe, version 1.3.0 (commit 9026b4b),
MIT License: see LICENSE and NOTICE in this folder.

The module files are unmodified copies, so a newer release can replace them file by file.
Only this file differs: it leaves out what this extension does not use (the latent
translators, the hff measurement and torch.compile). Nothing here downloads anything:
models are loaded from a local file with `load_upscaler_file`.
"""

from .model import ModelInfo, SteppeUpscaler, load_upscaler_file, parse_model_info
from .sampling import UpscaleSettings

__version__ = "1.3.0"

__all__ = ["ModelInfo", "SteppeUpscaler", "UpscaleSettings", "load_upscaler_file", "parse_model_info"]
