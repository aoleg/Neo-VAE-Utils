"""Latent upscaling with a Steppe model (TensorForger, `lib_vae_utils/steppe`).

A Steppe upscaler is a small generative model that turns the finished latent into the
latent of a picture twice as large. It is not a VAE: the checkpoint's own VAE decodes
the result, at the larger size. Models are trained per latent space; the FLUX.2 one
serves every model that uses the FLUX.2 VAE (MOSS-Image, FLUX.2 dev and klein).

FLUX.2 latents reach an extension in the layout the network expects (2x2 packed, 128
channels, batch norm normalized), so nothing is converted here.
"""

import os

import torch

from backend import memory_management

from .steppe import SteppeUpscaler, UpscaleSettings, load_upscaler_file
from .steppe.latent_spaces import get_latent_space

#   Steppe latent space -> (name of Forge's latent format class, what to call it)
LATENT_SPACES = {
    "flux_2": ("Flux2", "FLUX.2"),
}

#   the network's own estimate of its activations is rough
ACTIVATION_MARGIN = 1.2
#   kept free on top of the weights and the activations
RESERVE = 256 * 1024 * 1024

#   keyed by (path, dtype); a single entry, so switching files frees the previous one
_cache: dict[tuple[str, torch.dtype], SteppeUpscaler] = {}


def latent_format_name(sd_model) -> str | None:
    """`latent_format` is a class on the guess and an instance on the engine."""
    latent_format = getattr(getattr(sd_model, "model_config", None), "latent_format", None)
    if latent_format is None:
        return None
    return getattr(latent_format, "__name__", None) or type(latent_format).__name__


def latent_space_of(sd_model) -> str | None:
    """The Steppe latent space the loaded checkpoint works in, if it is a supported one."""
    name = latent_format_name(sd_model)
    return next((space for space, (expected, _) in LATENT_SPACES.items() if expected == name), None)


def resize(latents: torch.Tensor, size: tuple[int, int], latent_space: str) -> torch.Tensor:
    """Resample latents with plain bilinear interpolation, antialiased when shrinking.

    FLUX.2 latents are handed over 2x2 packed: neighbouring cells of one channel sit in
    four different channels, so interpolating them as they are scrambles the picture.
    They are unpacked first. The normalization is per packed channel, but the four
    positions of a channel differ by about 2 % at most, which is left as it is.

    args:
        latents: [B, C, H, W] as the sampler returned them
        size: (height, width) of the result, in cells of `latents`
    """
    space = get_latent_space(latent_space)
    patch = space.patch_size
    unpacked = space.unpack(latents.float().unsqueeze(2)).squeeze(2)
    resized = torch.nn.functional.interpolate(unpacked, size=(size[0] * patch, size[1] * patch), mode="bilinear", antialias=True)
    return space.pack(resized.unsqueeze(2)).squeeze(2).to(latents.dtype)


def get(path: os.PathLike, device: torch.device) -> SteppeUpscaler:
    """Load (or return the already loaded) upscaler for `path`; it stays on the CPU."""
    path = str(path)
    dtype = torch.bfloat16 if device.type != "cpu" and memory_management.should_use_bf16(device) else torch.float32
    key = (path, dtype)

    if key not in _cache:
        _cache.clear()
        #   Forge runs everything in inference mode; a model built outside it and moved
        #   inside ends up with half-converted parameters
        with torch.inference_mode():
            upscaler = load_upscaler_file(path, dtype)
        _cache[key] = upscaler
        space = LATENT_SPACES.get(upscaler.info.latent_space, (None, upscaler.info.latent_space))[1]
        memory_management.logger.info(f"VAE Utils: loaded {os.path.basename(path)} ({space} latent upscaler)")

    return _cache[key]


def memory_required(upscaler: SteppeUpscaler, latents: torch.Tensor) -> int:
    """Bytes of device memory one image needs: the weights, the activations, a reserve."""
    patch = upscaler.latent_space.patch_size
    window = 8
    height = -(-latents.shape[-2] * patch * 2 // window) * window
    width = -(-latents.shape[-1] * patch * 2 // window) * window
    weights = sum(parameter.numel() * parameter.element_size() for parameter in upscaler.model.parameters())
    return int(weights + ACTIVATION_MARGIN * upscaler.model.activation_bytes(1, height, width) + RESERVE)


@torch.inference_mode()
def upscale(
    upscaler: SteppeUpscaler,
    latents: torch.Tensor,
    seeds: list[int],
    hff: float | None,
    guidance: float,
    device: torch.device,
    interrupted=lambda: False,
) -> torch.Tensor | None:
    """Upscale a batch of latents 2x, one image at a time.

    args:
        latents: [B, C, H, W] as the sampler returned them
        seeds: one per image; the network starts from noise, so the seed makes the
            result repeatable
        hff: target amount of fine detail, 0...1; None lets the model choose
    returns:
        [B, C, 2H, 2W] on the device and in the dtype of `latents`, or None when the run
        was interrupted
    """
    model = upscaler.model
    memory_management.free_memory(memory_required(upscaler, latents), device)

    results = []
    try:
        model.to(device)
        for index in range(latents.shape[0]):
            if interrupted():
                return None
            settings = UpscaleSettings(hff=hff, guidance=float(guidance), seed=int(seeds[index % len(seeds)]))
            results.append(upscaler.upscale(latents[index : index + 1], settings, device=device))
    finally:
        model.to(memory_management.cpu)
        memory_management.soft_empty_cache()

    return torch.cat(results).to(device=latents.device, dtype=latents.dtype)
