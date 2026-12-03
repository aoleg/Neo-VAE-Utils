# Neo VAE Utils

Decode with *upscaling* VAEs — decoders that emit more than 3 channels and
pixel-shuffle them into an image at higher resolution — in **Forge Neo** and
**SwarmUI**.

The reference model is [spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x),
a decoder-only finetune of the Wan 2.1 VAE that outputs 12 channels instead of 3 and
therefore decodes straight to 2x resolution. Because **Krea 2**, Qwen-Image and Wan 2.1
all share the same 16-channel latent space, one decoder covers all of them.

Compared to decoding normally and then running an upscale model, the 2x decoder is
essentially free — the compute cost of decoding is virtually unchanged — and it removes
the speckle/polka-dot grain the stock Wan decoder is known for.

The Forge Neo side also runs *latent upscalers*: a small model doubles the finished latent, and the checkpoint's own VAE decodes it at twice the size. For models that use the **FLUX.2** VAE (**MOSS-Image**, FLUX.2 dev and klein) this is the only route, because there is no upscaling FLUX.2 VAE; the model is [TensorForger/Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2). For the Wan 2.1 latent space (**Krea 2**, Qwen-Image, Wan) it is a second route next to the upscaling VAE; the model is [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1). Both latent upscalers also serve as the Hires. fix upscaler.

This one repo contains two independent, self-contained extensions — a Forge Neo one at
the repo root, and a SwarmUI one alongside it — install whichever webui(s) you use.

## Models

| File | For | What it is | Source |
| --- | --- | --- | --- |
| `Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors` (508 MB) | Krea 2, Qwen-Image, Wan 2.1 | 2x upscaling VAE | [spacepxl/Wan2.1-VAE-upscale2x](https://huggingface.co/spacepxl/Wan2.1-VAE-upscale2x) |
| `steppe_flux_2_200M_1step.safetensors` (385 MB) | MOSS-Image, FLUX.2 (Forge Neo only) | 2x latent upscaler | [TensorForger/Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) |
| `steppe_wan_2_1_200M_1step.safetensors` (445 MB) | Krea 2, Qwen-Image, Wan 2.1 (Forge Neo only) | 2x latent upscaler | [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) |

All go in your webui's `models/VAE` folder.

In Forge Neo you do not have to fetch them yourself: a file that is not there yet is still in the list, marked `(download, ... MB)`, and is downloaded when you select it. See [Automatic download](#automatic-download).

---

## Forge Neo

### Install

Extensions → Install from URL:

```text
https://github.com/aoleg/Neo-VAE-Utils
```

Or clone into your Forge Neo `extensions` directory and restart:

```bash
git clone https://github.com/aoleg/Neo-VAE-Utils
```

No extra dependencies.

> [!IMPORTANT]
> Select the VAE in the **VAE Utils** accordion, **not** in the *VAE / Text Encoder*
> selector at the top of the page. That selector loads a VAE into the checkpoint at load
> time and builds the decoder with 3 output channels, so an upscaling VAE fails there
> with a tensor size mismatch and the checkpoint will not load at all.

### Usage

Open the **VAE Utils** accordion, enable it, and pick the decoder.

| Control | Default | Description |
| --- | --- | --- |
| Decoder VAE | `None` | Which upscaling decoder to use. The list holds upscaling decoders only: upscaling VAEs and latent upscalers. Ordinary VAEs are not listed. 🔄 rescans the folders. |
| Output | `Downscale to normal size` | See below. Picking a decoder sets the mode that suits it. |
| Downscale filter | `bilinear` | Resample filter, only used when downscaling. See the table below. |
| Gaussian blur | `0.5` | Kernel width for the `gaussian` filter. Higher = smoother, less grain. |
| Downscale in linear light | off | Resample in linear light instead of sRGB. |
| Upscaler detail | `0.9` | Latent upscalers only, also as the Hires. fix upscaler. Target amount of fine detail and sharpness, 0 to 1. `0` lets the model decide. |
| Upscaler guidance | `1` | Latent upscalers only, also as the Hires. fix upscaler. How strongly the detail setting is followed. `1` is off. |

The decoder must match the latent space of the loaded checkpoint: the Wan VAE or the Wan 2.1 latent upscaler for Krea 2, Qwen-Image and Wan, the FLUX.2 latent upscaler for MOSS-Image and FLUX.2. A mismatch is reported in the console and the picture is decoded normally.

#### Automatic download

A known decoder that is not on disk is listed as `name (download, ... MB)`. Selecting it downloads the file from its Hugging Face repository into `models/VAE`; the console shows the progress. The file is written under a temporary name, checked against its SHA-256, and only then given its real name, so an interrupted download leaves nothing broken behind. Nothing is downloaded unless you select such an entry, or generate with one selected (a pasted infotext or an API call can name it).

A file counts as present under any name and in any VAE folder: decoders are recognised by what the file holds, not by what it is called.

#### Output modes

**Downscale to normal size** — decode at 2x, then resample back down. The image comes out
at exactly the resolution you asked for, but noticeably cleaner than the stock decoder can
produce: the downsample averages away the decoder's residual noise. This is the safe
default and works everywhere, including inpainting.

**Upscale** — keep the decoder's native 2x output. A 1024x1024 generation is saved as
2048x2048. Nothing else in the pipeline changes; the extra resolution is real detail
reconstructed by the decoder, not an interpolation.

Picking a decoder in the list sets the mode that suits it: **Downscale to normal size** for an upscaling VAE, **Upscale** for a latent upscaler. You can change it afterwards.

#### Latent upscalers (FLUX.2 and Wan 2.1)

A latent upscaler is not a VAE. It is a small generative model ([Steppe](https://github.com/TensorForger/ComfyUI-Steppe), about 200 M parameters, one step) that turns the finished latent into the latent of a picture twice as large. The checkpoint's own VAE then decodes it. There is no second sampling pass and no prompt. Each model works in one latent space: the FLUX.2 one for MOSS-Image and FLUX.2, the Wan 2.1 one for Krea 2, Qwen-Image and Wan.

- **What it is for:** a 2x picture. The added detail is generated, so it is plausible rather than recovered. By the author's own notes small text and small background faces gain the least.
- **Downscale to normal size** works here too, but expect little from it: the picture still comes from the checkpoint's own decoder. For FLUX.2 the halved picture measured 0.2 to 0.6 dB below the plain decode, for Wan 2.1 0.1 to 0.2 dB below.
- **Cost:** the upscaler itself is light (about 0.4 GB of weights, under 1 GB of working memory). The decode is not, because the VAE now decodes four times the pixels. Forge falls back to tiled decoding by itself when that does not fit.
- **Upscaler detail** is the model's own sharpness control (`hff`). `0.9` is the author's default. **Upscaler guidance** above `1` makes the model follow it more strongly; the one-step FLUX.2 models were trained for 1 to 2.
- **The result is repeatable:** the upscaler starts from noise that is seeded with the image's seed.
- Any other Steppe FLUX.2 or Wan 2.1 upscaler file in a VAE folder (the 20M lite models, the multi step base models) is listed and works too. Only the default 200M one-step model of each is offered for download. Steppe's latent translators are not supported and not listed.
- **Krea 2 and the other Wan models, which 2x route:** measured on 60 pictures per size (halved, encoded, brought back to 2x and compared with the original; RTX 5090, bf16), the Wan 2.1 latent upscaler comes closer to the real 2x picture than the upscaling Wan VAE. Fine-detail energy against the original: 1.01 to 1.02 at detail 0.9, against 1.09 to 1.11 for the upscaling VAE and 0.55 for a plain decode enlarged with bicubic. PSNR: 0.65 to 0.70 dB below bicubic (worst picture -1.8 dB, 4 to 7 of 60 above it), against 1.8 to 1.9 dB below (worst -2.5 dB, none above) for the upscaling VAE. Halved back to the normal size, the latent upscaler is 0.1 to 0.2 dB below the plain decode and the upscaling VAE 1.5 dB below.
- **Cost with Krea 2** (Turbo, 8 steps, RTX 5090): 1024 to 2048 px took 4.3 s, against 3.9 s with the upscaling Wan VAE and 3.0 s without either; 1536 to 3072 px took 10.4 s against 7.5 s. The upscaler step itself takes 0.25 s at 1024 px and 0.33 s at 1536 px, with a peak of 0.74 GiB.
- With Wan models it upscales pictures. A Wan video latent would be doubled frame by frame, with no frames added; that has not been tested.
- It is skipped, with a console message, when PiD is enabled: PiD takes the latent for itself.

#### Latent upscaler as the Hires. fix upscaler

Every latent upscaler is also listed in **Hires. fix → Upscaler** as `Latent (file name)`, for example `Latent (steppe_flux_2_200M_1step)` or `Latent (steppe_wan_2_1_200M_1step)`. Forge then runs its second sampling pass on the upscaler's latent instead of an interpolated one. This is the route for small detail that the first pass could not form, such as faces in a crowd: in the second pass the model redraws them with four times the tokens.

- It works whether VAE Utils is enabled or not. Only the **Upscaler detail** and **Upscaler guidance** sliders are read. A file that is not on disk yet is downloaded when the generation reaches it.
- Forge's own `Latent` modes do not work with FLUX.2 checkpoints: they interpolate the packed latent as it is, and the picture comes out scrambled. This entry is the latent route that does work. With Wan checkpoints Forge's `Latent` modes work, as plain interpolation.
- **Upscale by 2** uses the upscaler's result as it is. Any other factor is reached from the doubled latent by plain interpolation, which costs sharpness.
- Start with **Denoising strength** 0.5 to 0.55 and **Upscaler detail** 0. In one test picture (a crowd, 1024 to 2048 px) a strength of 0.4 left the small faces malformed and a detail of 0.9 sharpened their defects. At 0.55 with detail 0 they were redrawn as faces, and the picture was sharper than with the `None` (Lanczos) upscaler at the same strength.
- With Krea 2 Turbo (8 steps, the same crowd test at 0.55) the `None`, Forge `Latent` and Steppe upscalers all redrew the small faces as faces; at that strength Turbo also recomposes much of the crowd, so the one picture does not rank them.
- If the upscaler cannot run (out of memory, a failed download), the latent is enlarged by plain interpolation, the console says why, and the infotext gets `vae_utils_hires: plain interpolation`.
- With VAE Utils enabled in **Upscale** mode at the same time, the result of the hires pass is doubled once more. For Krea 2 that can be the upscaling Wan VAE: the Wan 2.1 latent upscaler in Hires. fix and the upscaling VAE in VAE Utils give 4x.
- The entries are made when the UI starts. A file added later appears after *Reload UI*.

#### Choosing a downscale filter

The two things that make a downscaled image look wrong are *aliasing* (high-frequency
decoder grain folding back down as mottled noise) and *ringing* (bright/dark halos at
edges, which read as oversharpening). They come from different filter properties, so
they need to be traded off deliberately:

| filter | taps | detail kept | grain surviving | ringing |
| --- | ---: | ---: | ---: | ---: |
| `gaussian` σ=0.5 | 6 | 0.458 | **9.1%** | 0.0% |
| `bilinear` *(default)* | 4 | 0.542 | 11.6% | 0.0% |
| `hamming` | 4 | 0.593 | 15.6% | 0.0% |
| `bicubic` | 8 | 0.814 | 18.5% | 4.7% |
| `lanczos` | 12 | **1.000** | 19.6% | **8.2%** |
| `area` | 2 | 0.815 | **36.2%** | 0.0% |

Measured on synthetic test signals for a 2x downscale — "grain surviving" is the share of
pure above-Nyquist energy that survives (lower is cleaner), "ringing" is edge overshoot as
a percentage of edge height, "detail kept" is retention at 0.20 cycles/px.

- **`bilinear` (default)** is the best balance in side-by-side use: essentially as clean
  as `gaussian`, a little crisper, and it needs no tuning.
- **`gaussian`** rejects the most grain with mathematically zero ringing, and the
  **Gaussian blur** slider lets you dial the exact softness you want. This is also
  literally what the model author recommends — *"a slight blur and downsample"*.
  In practice **0.3–0.5 are hard to tell apart, 0.6 is subtle but visible, and 0.8 is
  noticeably soft** — so treat ~0.6 as the first setting worth reaching for if the
  default still looks too crisp.
- **`hamming`** sits between `bilinear` and `bicubic`; no ringing, a touch more bite.
- **`lanczos`** retains the most detail but has by far the worst ringing. It is the
  "keep every last detail" option, **not** the clean one — if the image looks
  oversharpened, this will make it worse.
- **`area`** is only a 2-tap box average and barely low-passes at all, leaving 3-4x more
  grain than anything else here. It was the old default; it is kept for compatibility but
  is not recommended.

On a real encode→decode→downscale round-trip against ground truth, the ordering holds:
`gaussian` σ=0.5 scored best (36.23 dB) and `lanczos` worst (35.52 dB). Note that test
uses *encoded* latents, which is the decoder's best case — spacepxl's notes on latent
degradation mean **generated** latents carry more artifacts, so the gap in real use is
wider than those numbers suggest.

#### Downscale in linear light

Resamples with the sRGB transfer curve undone, so pixels average as light rather than as
code values. Mainly changes how bright speckles blend into their surroundings.

Measured, it is a very slight *negative* on reconstruction accuracy (36.23 → 35.97 dB with
`gaussian` σ=0.5), so it is **off by default** and offered as a look preference rather
than a quality setting.

#### Notes

- **Encoding is untouched.** Only the decoder is replaced; `encode()` is delegated back to
  the checkpoint's own VAE, so img2img and any re-encode behave exactly as they would
  without this extension.
- **Inpainting forces the downscale mode.** The result has to be composited back into the
  original image at its original size, so the extra resolution cannot survive that path.
  The extension detects this and downscales, with a warning in the console.
- **The generation's `Size:` in the infotext is the latent size**, not the file size, when
  running in Upscale mode. `vae_utils_scale` records the actual factor.
- Tiled decoding (Forge's OOM fallback, and `--vae-always-tiled`) works — the shuffle is
  applied once, after the tiles are reassembled.
- **Only upscaling decoders are listed.** An ordinary VAE has nothing to do here: select it in *VAE / Text Encoder* as usual. An infotext from an older version that names an ordinary VAE is reported in the console and the picture is decoded normally.
- **Do not select these files in *VAE / Text Encoder*.** They sit in `models/VAE`, so Forge lists them there, but neither kind loads as an ordinary VAE.

### How it works

Forge Neo's `backend.nn.wan_vae.WanVAE` already exposes `conv_out_channels` separately
from `image_channels`, so the model class needs no changes — it is just never constructed
with anything but 3. This extension:

1. reads the channel counts back out of the checkpoint (`decoder.head.2.weight` is
   `[12, 96, 3, 3, 3]` for the 2x model) and builds `WanVAE` to match;
2. wraps it in a `backend.patcher.vae.VAE` subclass that overrides `process_output()` —
   the one point every decode path funnels through — to pixel-shuffle 12 channels into
   RGB at 2x, and optionally resample back down;
3. swaps that object into `p.sd_model.forge_objects.vae` in `process_before_every_sampling`.

Forge re-copies `forge_objects` from `forge_objects_after_applying_lora` before every
sampling pass, so the swap is scoped to the pass that follows and never has to be undone.
The raw decoder is still 8x spatial, so tiling ratios stay correct with no other changes.

`area`, `bilinear` and `bicubic` use PyTorch's own antialiased `F.interpolate`. PyTorch has
no Lanczos, Hamming or Gaussian resampler, so those are built as explicit kernels and
applied as a separable strided convolution — in float, on GPU, with no 8-bit round trip
(which is why Pillow isn't used). Because the downscale factor is always a whole number,
a single fixed kernel per axis is exactly correct; the only subtlety is that an output
pixel's centre lands on a half-integer input coordinate for even factors and a whole one
for odd, so the tap count has to carry the same parity or the image shifts half a pixel.

The latent upscaler takes a different path, because there is nothing to replace in the decoder:

1. `process_before_every_sampling` only checks that the checkpoint uses the upscaler's latent space and, if the file is missing, downloads it before any sampling time is spent;
2. `post_sample`, which fires after the last sampling pass and before the decode, runs the network on the latent and hands back one twice as large. The network takes latents as the VAE hands them over, and Forge's sampler works on the output of the latent format's `process_in`, so that is undone before the network and redone after it. For FLUX.2 both steps do nothing (the latents are already 2x2 packed, 128 channels and batch norm normalized); for Wan 2.1 they are the per channel normalization, and the latent is five dimensional (`[B, 16, T, H, W]`, one frame for a picture);
3. Forge decodes that latent with the checkpoint's own VAE as usual. For **Downscale to normal size** the VAE is replaced for this one decode by a shallow copy whose `process_output()` resamples the picture down, with the same filters as above.

The network is loaded on the CPU, moved to the GPU for the pass (after asking Forge to free the memory it needs) and moved back before the decode. If it fails or runs out of memory, the latent is left alone and the picture is decoded at its normal size.

As the Hires. fix upscaler the same network runs between the two sampling passes. The names are added to `shared.latent_upscale_modes`, which is where Forge's Hires. fix list comes from. Forge has no hook that sees the first pass latent before it is enlarged, so the extension wraps `sample_hr_pass` on the processing object of that one generation and hands Forge a latent that already has the target size.

Which files are listed is decided from the safetensors header alone, so scanning the VAE folders loads no weights: an upscaling Wan VAE has a decoder head with 3 x scale² output channels, a latent upscaler names its latent space in the file metadata.

Nothing in `sd-webui-forge-classic` is modified.

### Files

`scripts/neo_vae_utils.py` (the Forge Script) and `lib_vae_utils/`: `upscale_vae.py` (the decode-side VAE wrapper), `latent_upscale.py` (the latent upscaler step), `catalog.py` (which files are listed, and the downloads) and `steppe/` (the Steppe networks, unmodified copies from ComfyUI-Steppe 1.3.0, MIT, with their `LICENSE` and `NOTICE`). Everything else in the repo belongs to the SwarmUI side below.

---

## SwarmUI

Unlike Forge Neo, SwarmUI's backend *is* an actual ComfyUI instance, so this side of the
repo doesn't reimplement any VAE math — it installs spacepxl's original
[ComfyUI-VAE-Utils](https://github.com/spacepxl/ComfyUI-VAE-Utils) node pack unmodified
and adds a small C# extension that wires it into the normal generation graph.

### Install

Clone into your SwarmUI `src/Extensions` directory and restart (or run the `update`
script):

```bash
cd src/Extensions
git clone https://github.com/aoleg/Neo-VAE-Utils VAE-Utils
```

Open **Advanced Options → VAE Utils**, enable it, and click **Install VAE Utils** — this
one-click-installs spacepxl's `ComfyUI-VAE-Utils` node pack (MIT License) onto your comfy
backend. Restart the backend afterward.

The SwarmUI side covers the upscaling Wan VAE only. It has no latent upscaler, no automatic download, and its list shows every VAE file; download the Wan file yourself into `Models/VAE`.

### Usage

| Parameter | Default | Description |
| --- | --- | --- |
| Decoder VAE | `None` | Which VAE file to decode with. The upscale factor is auto-detected from the checkpoint. |
| Output | `Downscale to normal size` | Same two modes as the Forge Neo side, see above. |
| Downscale Filter | `area` | `area` / `bicubic` / `bilinear`, only used when downscaling. |

Same recommendation as Forge Neo: `area` for the cleanest/most denoised result, `bicubic`
or `bilinear` for a touch more apparent sharpness.

#### Notes

- **Encoding is untouched.** Only the final decode node is replaced; the normal `VAE`
  parameter (or the checkpoint's own baked-in VAE) still handles img2img encoding.
- Do **not** put the upscaling VAE in the stock **VAE** parameter — the same tensor-size
  mismatch as Forge Neo applies, since it also goes through stock ComfyUI `VAELoader`.
- **A masked-crop composite (eg "Inpaint Only Masked") forces the downscale mode** — the
  decoded region gets pasted back into the original-size canvas afterward, so the extra
  resolution can't survive that path.
- Set alongside a **Pixel Decoder Model** (PiD), VAE Utils is skipped with a console
  warning — the two are mutually exclusive decode paths.
- VAE tiling settings (`VAE Tile Size` etc.) are respected if set.
- Any Wan-family VAE can be selected, including ordinary 3-channel ones; a 1x VAE simply
  decodes normally.

### How it works

`VAEUtilsExtension.cs` registers a `VAE Utils` parameter group and, at workflow-generation
time, takes over node ID `8` — the reserved "Final VAEDecode" slot — building
`VAEUtils_CustomVAELoader` + `VAEUtils_VAEDecodeTiled` nodes instead of the stock
`VAELoader`/`VAEDecode`. The upscale factor is read directly from the checkpoint's
`decoder.head.2.weight` shape (via `T2IModel.GetMetadataHeaderFrom`), the same detection
Forge Neo's side does. For downscale mode, a stock `ImageScaleBy` node resamples the
result back down — no custom node needed, since ComfyUI's built-in scaler already
supports `area`/`bicubic`/`bilinear`.

Compiles and loads cleanly against SwarmUI (verified with `dotnet build` against the real
`SwarmUI.dll`, and a live server startup showing the extension prepped alongside the
built-ins with no errors). End-to-end generation through a live comfy backend has not been
tested — please report back if you hit issues.

### Files

`VAEUtilsExtension.cs`, `VAEUtilsExtension.csproj`, and `Assets/vae_utils_install.js`.
Everything else in the repo belongs to the Forge Neo side above.

## Credits

- [spacepxl](https://huggingface.co/spacepxl) — the Wan2.1-VAE-upscale2x model and the
  original [ComfyUI-VAE-Utils](https://github.com/spacepxl/ComfyUI-VAE-Utils) nodes.
- [TensorForger](https://huggingface.co/TensorForger) — the Steppe latent upscalers and [ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe), whose network code is included here under its MIT License.
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) — Forge Neo.
- [mcmonkey](https://github.com/mcmonkeyprojects/SwarmUI) — SwarmUI.
