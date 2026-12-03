"""What the "Decoder VAE" list offers: the upscaling decoders found on disk, and the
known ones that are not there yet and can be downloaded.

A file is recognised by what it holds, never by its name:

- an upscaling Wan VAE has a decoder head that emits 3 x scale^2 channels instead of 3
  (`decoder.head.2.weight`, 12 channels for the 2x model);
- a latent upscaler (a Steppe model) says so in its safetensors metadata.

Both are read from the safetensors header alone, so a scan loads no weights. Ordinary
VAEs match neither and are left out of the list.
"""

import json
import os
import struct
import threading
from dataclasses import dataclass

#   a Wan VAE whose decoder writes the picture at a higher resolution
KIND_WAN_VAE = "wan_vae"
#   a model that upscales the latent; the checkpoint's own VAE then decodes it
KIND_LATENT_UPSCALER = "latent_upscaler"

#   latent spaces of the latent upscalers this extension can run
LATENT_UPSCALER_SPACES = ("flux_2", "wan_2_1")

#   the latent upscalers this extension runs all double the size
LATENT_UPSCALER_SCALE = 2

_MAXIMUM_HEADER = 100 * 1024 * 1024


@dataclass(frozen=True)
class Download:
    """A decoder that can be fetched from its Hugging Face repository."""

    name: str
    repository: str
    size: int
    sha256: str
    kind: str
    latent_space: str
    scale: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repository}/resolve/main/{self.name}"


DOWNLOADS: tuple[Download, ...] = (
    Download(
        name="Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors",
        repository="spacepxl/Wan2.1-VAE-upscale2x",
        size=507684560,
        sha256="2413554bbec24215185662d009893cf4666b8e777efece2d895e03e1a6b63e06",
        kind=KIND_WAN_VAE,
        latent_space="wan_2_1",
        scale=2,
    ),
    Download(
        name="steppe_flux_2_200M_1step.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        size=385123048,
        sha256="66adb14dab1db5115f3db3d9ee439ca528d630c92734ecc6542c8284b48a092a",
        kind=KIND_LATENT_UPSCALER,
        latent_space="flux_2",
        scale=2,
    ),
    Download(
        name="steppe_wan_2_1_200M_1step.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        size=444828864,
        sha256="ee61db8a6b754d690bdbd0deac31633beb1e0b2c46e14779133ba5f9230c0ce0",
        kind=KIND_LATENT_UPSCALER,
        latent_space="wan_2_1",
        scale=2,
    ),
)


@dataclass(frozen=True)
class Decoder:
    """One entry of the list. `path` is None while the file is not on disk."""

    name: str
    kind: str
    latent_space: str
    scale: int
    path: str | None = None
    download: Download | None = None

    @property
    def label(self) -> str:
        if self.path is not None or self.download is None:
            return self.name
        return f"{self.name} (download, {round(self.download.size / 1e6)} MB)"


def read_header(path: os.PathLike) -> dict:
    """The JSON header of a safetensors file: tensor names, shapes and the metadata."""
    with open(path, "rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        if not 0 < length <= _MAXIMUM_HEADER:
            raise ValueError(f"not a safetensors file: header of {length} bytes")
        return json.loads(file.read(length))


def scale_of_channels(out_channels: int) -> int:
    """12 -> 2, 27 -> 3; 0 when the count is not 3 x (a whole scale)^2."""
    if out_channels <= 0 or out_channels % 3:
        return 0
    scale = round((out_channels // 3) ** 0.5)
    return scale if 3 * scale * scale == out_channels else 0


def _classify(header: dict, path: str) -> tuple[str, str, int] | None:
    head = header.get("decoder.head.2.weight")
    if isinstance(head, dict) and "conv2.weight" in header and "encoder.conv1.weight" in header:
        scale = scale_of_channels(int((head.get("shape") or [0])[0]))
        return (KIND_WAN_VAE, "wan_2_1", scale) if scale > 1 else None

    metadata = header.get("__metadata__")
    if isinstance(metadata, dict) and metadata:
        from .steppe import parse_model_info

        info = parse_model_info(path, metadata)
        if info is not None and not info.is_translator and info.latent_space in LATENT_UPSCALER_SPACES:
            return KIND_LATENT_UPSCALER, info.latent_space, LATENT_UPSCALER_SCALE

    return None


_inspected: dict[tuple[str, float, int], tuple[str, str, int] | None] = {}


def inspect(path: os.PathLike) -> tuple[str, str, int] | None:
    """(kind, latent space, scale) of an upscaling decoder, None for any other file."""
    path = str(path)
    if not path.lower().endswith((".safetensors", ".sft")):
        return None

    try:
        key = (path, os.path.getmtime(path), os.path.getsize(path))
    except OSError:
        return None

    if key not in _inspected:
        try:
            result = _classify(read_header(path), path)
        except Exception:
            result = None
        if len(_inspected) >= 4096:
            _inspected.clear()
        _inspected[key] = result

    return _inspected[key]


def scan(files: dict[str, os.PathLike]) -> list[Decoder]:
    """The list for the drop-down: the decoders among `files` (name -> path), then the
    known ones that are missing.

    A known decoder counts as present when a file has its name, or when a decoder of the
    same kind has exactly its size, so a renamed copy does not bring the download entry
    back.
    """
    found: list[Decoder] = []
    sizes: set[tuple[str, int]] = set()

    for name, path in files.items():
        if (result := inspect(path)) is None:
            continue
        kind, latent_space, scale = result
        found.append(Decoder(name, kind, latent_space, scale, path=str(path)))
        sizes.add((kind, os.path.getsize(path)))

    missing = [
        Decoder(item.name, item.kind, item.latent_space, item.scale, download=item)
        for item in DOWNLOADS
        if item.name not in files and (item.kind, item.size) not in sizes
    ]

    return found + missing


def find(files: dict[str, os.PathLike], name: str) -> Decoder | None:
    return next((decoder for decoder in scan(files) if decoder.name == name), None)


_download_lock = threading.Lock()


def download(item: Download, directory: os.PathLike) -> str:
    """Fetch `item` into `directory` and return its path. The file is written under a
    temporary name, checked against its SHA-256 and only then given its real name, so an
    interrupted download never leaves a broken decoder behind."""
    with _download_lock:  # the list and the generation may both ask for the same file
        path = os.path.join(directory, item.name)
        if os.path.isfile(path):
            return path

        from modules.util import load_file_from_url

        return load_file_from_url(item.url, model_dir=str(directory), file_name=item.name, hash_prefix=item.sha256)
