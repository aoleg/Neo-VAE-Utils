"""Latent upscaling with a Steppe model (TensorForger, `lib_vae_utils/steppe`).

A Steppe upscaler is a small generative model that turns the finished latent into the
latent of a picture twice as large. It is not a VAE: the checkpoint's own VAE decodes
the result, at the larger size. Models are trained per latent space: the FLUX.2 one
serves every model that uses the FLUX.2 VAE (MOSS-Image, FLUX.2 dev and klein), the
Wan 2.1 one every model that uses the Wan 2.1 VAE (Krea 2, Qwen-Image, Wan).

The network takes latents as the VAE hands them over. Forge's samplers work on the
output of the latent format's `process_in`, which is undone before the network and
redone after it: for FLUX.2 both are the identity (the latents are 2x2 packed, 128
channels and batch norm normalized already), for Wan 2.1 they are the per channel
normalization. Wan latents are five dimensional, [B, 16, T, H, W], one frame for a
picture.
"""

import os

import torch

from backend import memory_management

from .steppe import SteppeUpscaler, UpscaleSettings, load_upscaler_file
from .steppe.latent_spaces import get_latent_space

#   Steppe latent space -> (name of Forge's latent format class, what to call it)
LATENT_SPACES = {
    "flux_2": ("Flux2", "FLUX.2"),
    "wan_2_1": ("Wan21", "Wan 2.1"),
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
    positions of a channel differ by about 2 % at most, which is left as it is. Wan
    latents are not packed; their frames are resampled one by one.

    args:
        latents: [B, C, H, W] or [B, C, T, H, W] as the sampler returned them
        size: (height, width) of the result, in cells of `latents`
    """
    space = get_latent_space(latent_space)
    patch = space.patch_size
    video = latents.ndim == 5
    unpacked = space.unpack(latents.float() if video else latents.float().unsqueeze(2))
    batch, channels, frames = unpacked.shape[:3]
    folded = unpacked.movedim(2, 1).reshape(batch * frames, channels, *unpacked.shape[-2:])
    resized = torch.nn.functional.interpolate(folded, size=(size[0] * patch, size[1] * patch), mode="bilinear", antialias=True)
    resized = resized.reshape(batch, frames, channels, *resized.shape[-2:]).movedim(1, 2)
    packed = space.pack(resized)
    return (packed if video else packed.squeeze(2)).to(latents.dtype)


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
    model = upscaler.model
    patch = upscaler.latent_space.patch_size
    window = 8
    frames = latents.shape[2] if latents.ndim == 5 else 1
    height = -(-latents.shape[-2] * patch * 2 // window) * window
    width = -(-latents.shape[-1] * patch * 2 // window) * window
    weights = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    if model.supports_temporal:  # the Wan network also asks whether frames are added
        activations = model.activation_bytes(frames, height, width, False)
    else:
        activations = model.activation_bytes(frames, height, width)
    return int(weights + ACTIVATION_MARGIN * activations + RESERVE)


@torch.inference_mode()
def upscale(
    upscaler: SteppeUpscaler,
    latents: torch.Tensor,
    seeds: list[int],
    hff: float | None,
    guidance: float,
    device: torch.device,
    interrupted=lambda: False,
    latent_format=None,
) -> torch.Tensor | None:
    """Upscale a batch of latents 2x, one image at a time.

    args:
        latents: [B, C, H, W] or [B, C, T, H, W] as the sampler returned them
        seeds: one per image; the network starts from noise, so the seed makes the
            result repeatable
        hff: target amount of fine detail, 0...1; None lets the model choose
        latent_format: the checkpoint's; its `process_out` turns the sampler's latents
            into the VAE's, and `process_in` turns the result back. None = the same.
    returns:
        the latents at twice the height and width, in the layout, on the device and in
        the dtype of `latents`, or None when the run was interrupted
    """
    model = upscaler.model
    memory_management.free_memory(memory_required(upscaler, latents), device)

    video = latents.ndim == 5
    vae_latents = latents.float() if video else latents.float().unsqueeze(2)
    if latent_format is not None:
        vae_latents = latent_format.process_out(vae_latents)

    results = []
    try:
        model.to(device)
        for index in range(latents.shape[0]):
            if interrupted():
                return None
            settings = UpscaleSettings(hff=hff, guidance=float(guidance), seed=int(seeds[index % len(seeds)]))
            results.append(upscaler.upscale(vae_latents[index : index + 1], settings, device=device))
    finally:
        model.to(memory_management.cpu)
        memory_management.soft_empty_cache()

    upscaled = torch.cat(results).to(device=latents.device)
    if latent_format is not None:
        upscaled = latent_format.process_in(upscaled)
    return (upscaled if video else upscaled.squeeze(2)).to(dtype=latents.dtype)
