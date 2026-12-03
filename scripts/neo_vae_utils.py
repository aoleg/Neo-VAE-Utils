import os

import gradio as gr
import torch

from lib_vae_utils import catalog, latent_upscale, upscale_vae

from backend import memory_management
from modules import processing, script_callbacks, scripts, sd_vae, shared
from modules.processing import StableDiffusionProcessing, logger
from modules.shared import state
from modules.ui import refresh_symbol
from modules.ui_components import InputAccordion, ToolButton

NONE = "None"

MODE_UPSCALE = "Upscale"
MODE_NORMAL = "Downscale to normal size"

DEFAULT_HFF = 0.9
DEFAULT_GUIDANCE = 1.0

#   decoders of other extensions that take the latent for themselves after sampling
PIXEL_DECODER_SCRIPTS = ("PiD (Neo)", "PiD Integrated")


def restore(sd_model):
    """Undo our swap wherever it may have ended up.

    `forge_objects.vae` is normally transient — Forge re-copies it from
    `forge_objects_after_applying_lora` before every pass — but applying a LoRA
    rebuilds that copy from the *live* objects and only resets `unet` and `clip`
    (`sd_forge_lora/networks.py`), so a swapped VAE can get baked in for good.
    Cheap to just check for ourselves and undo it.
    """
    original = getattr(sd_model, "forge_objects_original", None)
    if original is None:
        return

    for objects in (sd_model.forge_objects, sd_model.forge_objects_after_applying_lora):
        if objects is None:
            continue
        if isinstance(objects.vae, upscale_vae.UpscaleDecodeVAE):
            objects.vae = objects.vae.source or original.vae
        elif (source := getattr(objects.vae, "vae_utils_source", None)) is not None:
            objects.vae = source


def choices() -> list[tuple[str, str]]:
    """(label, value) pairs: upscaling decoders only, the missing known ones marked."""
    return [(NONE, NONE), *((decoder.label, decoder.name) for decoder in catalog.scan(sd_vae.vae_dict))]


def fetch(decoder: catalog.Decoder) -> catalog.Decoder | None:
    """Download a missing decoder into `models/VAE` and return its entry on disk."""
    logger.info(f"VAE Utils: downloading {decoder.name} from {decoder.download.repository}")
    catalog.download(decoder.download, sd_vae.vae_path)
    sd_vae.refresh_vae_list()
    return catalog.find(sd_vae.vae_dict, decoder.name)


def resolve(name: str) -> catalog.Decoder | None:
    """The decoder called `name`, on disk: downloaded first when it is a known one that
    is missing. None, with the reason in the console, when there is no such decoder."""
    decoder = catalog.find(sd_vae.vae_dict, name)
    if decoder is None:
        sd_vae.refresh_vae_list()
        decoder = catalog.find(sd_vae.vae_dict, name)

    if decoder is None:
        reason = "is not an upscaling decoder" if name in sd_vae.vae_dict else "was not found"
        logger.error(f'VAE Utils: "{name}" {reason}; skipping')
        return None

    if decoder.path is None:
        try:
            decoder = fetch(decoder)
        except Exception as e:
            logger.error(f"VAE Utils: could not download {name}\n{e}")
            return None
        if decoder is None or decoder.path is None:
            logger.error(f"VAE Utils: {name} was downloaded but is not in the VAE list; skipping")
            return None

    return decoder


def pixel_decoder_enabled(p: StableDiffusionProcessing) -> str | None:
    """Title of an enabled extension that decodes the latent itself, if there is one."""
    try:
        for script in p.scripts.alwayson_scripts:
            if script.title() in PIXEL_DECODER_SCRIPTS and p.script_args[script.args_from] is True:
                return script.title()
    except Exception:
        pass
    return None


#   Hires. fix upscaler name -> file name of the latent upscaler behind it
hires_upscalers: dict[str, str] = {}


def hires_name(file_name: str) -> str:
    """What a latent upscaler file is called in the Hires. fix upscaler list."""
    return f"Latent ({os.path.splitext(file_name)[0]})"


def register_hires_upscalers():
    """List every latent upscaler, the missing known ones included, as a Hires. fix
    upscaler.

    Forge reads its latent upscale modes from `shared.latent_upscale_modes`, and enlarges
    the first pass latent with the interpolation an entry names. Ours name plain
    bilinear: `hires_upscale` hands Forge a latent that already has the target size, which
    that interpolation leaves as it is.
    """
    modes = shared.latent_upscale_modes
    for name in [name for name, mode in modes.items() if mode.get("vae_utils")]:
        del modes[name]  # ours from before a UI reload; the file may be gone
    hires_upscalers.clear()

    for decoder in catalog.scan(sd_vae.vae_dict):
        if decoder.kind == catalog.KIND_LATENT_UPSCALER:
            name = hires_name(decoder.name)
            hires_upscalers[name] = decoder.name
            modes[name] = {"mode": "bilinear", "antialias": False, "vae_utils": True}


script_callbacks.on_before_ui(register_hires_upscalers)


#   what hires_upscale did with the first pass latent
HIRES_UPSCALED = "upscaled"  # the latent upscaler ran
HIRES_PLAIN = "plain"  # plain interpolation, done here
HIRES_FORGE = "forge"  # left to Forge's own latent interpolation
HIRES_NOTHING = "nothing"


@torch.inference_mode()
def hires_upscale(p: StableDiffusionProcessing, samples: torch.Tensor, seeds: list, hff: float, guidance: float) -> tuple[torch.Tensor | None, str]:
    """The first pass latent enlarged to the Hires. fix size with the latent upscaler
    that is selected there, and what was done to get it.

    The upscaler doubles; any other factor is reached from the doubled latent by plain
    interpolation. When the upscaler cannot run, the reason goes to the console and the
    latent is enlarged by plain interpolation alone. That is done here, in the unpacked
    layout: Forge's own "Latent" modes interpolate a packed FLUX.2 latent as it is, which
    scrambles the picture.

    returns:
        the latent at the target size, or None to hand Forge the latent as it came
    """
    file_name = hires_upscalers.get(p.hr_upscaler)
    if file_name is None or not isinstance(samples, torch.Tensor) or state.interrupted:
        return None, HIRES_NOTHING

    target = (p.hr_upscale_to_y // processing.opt_f, p.hr_upscale_to_x // processing.opt_f)
    if samples.ndim not in (4, 5) or target == tuple(samples.shape[-2:]):
        return None, HIRES_NOTHING

    space = latent_upscale.latent_space_of(p.sd_model)
    if space is None:
        supported = ", ".join(label for _, label in latent_upscale.LATENT_SPACES.values())
        logger.error(f"VAE Utils: {file_name} needs a checkpoint that works in one of these latent spaces: {supported}; using Forge's latent interpolation instead")
        return None, HIRES_FORGE

    fallback = "enlarging the latent with plain interpolation instead"
    upscaled = None

    if target[0] > samples.shape[-2] or target[1] > samples.shape[-1]:
        decoder = resolve(file_name)
        if decoder is not None and decoder.latent_space != space:
            logger.error(f"VAE Utils: {file_name} upscales {latent_upscale.LATENT_SPACES[decoder.latent_space][1]} latents, which the loaded checkpoint does not use; {fallback}")
        elif decoder is not None:
            hff_value = float(hff) if hff and hff > 0 else None
            device = memory_management.get_torch_device()
            try:
                upscaler = latent_upscale.get(decoder.path, device)
                upscaled = latent_upscale.upscale(
                    upscaler,
                    samples,
                    [int(seed) for seed in seeds or [0]],
                    hff_value,
                    guidance,
                    device,
                    interrupted=lambda: state.interrupted or state.skipped,
                    latent_format=p.sd_model.model_config.latent_format,
                )
            except Exception as e:
                kind = "ran out of memory" if memory_management.is_oom(e) else "failed"
                logger.error(f"VAE Utils: the latent upscaler {kind}; {fallback}\n{e}")
            else:
                if upscaled is None:  # interrupted
                    return None, HIRES_NOTHING
        else:
            logger.error(f"VAE Utils: {fallback}")

    if upscaled is None:
        return latent_upscale.resize(samples, target, space), HIRES_PLAIN
    if tuple(upscaled.shape[-2:]) != target:
        upscaled = latent_upscale.resize(upscaled, target, space)
    return upscaled, HIRES_UPSCALED


def install_hires_upscaler(p: StableDiffusionProcessing, hff: float, guidance: float):
    """Put the latent upscaler in front of this generation's Hires. fix pass.

    No hook sees the first pass latent before Forge enlarges it, so the pass itself is
    wrapped, on this one processing object.
    """
    if getattr(vars(p).get("sample_hr_pass"), "vae_utils", False):
        del p.sample_hr_pass  # came along with a copy of another processing object

    if not getattr(p, "enable_hr", False) or getattr(p, "hr_upscaler", None) not in hires_upscalers:
        return

    inner = p.sample_hr_pass

    def sample_hr_pass(samples, decoded_samples, seeds, *args, **kwargs):
        enlarged, done = hires_upscale(p, samples, seeds, hff, guidance)
        result = inner(samples if enlarged is None else enlarged, decoded_samples, seeds, *args, **kwargs)

        #   the infotext says what was done, not what was asked for
        if done == HIRES_UPSCALED:
            p.extra_generation_params["vae_utils_hff"] = f"{float(hff):g}" if hff and hff > 0 else 0
            if guidance != DEFAULT_GUIDANCE:
                p.extra_generation_params["vae_utils_guidance"] = f"{float(guidance):g}"
        elif done == HIRES_PLAIN:
            p.extra_generation_params["vae_utils_hires"] = "plain interpolation"
        elif done == HIRES_FORGE:
            p.extra_generation_params["Hires upscaler"] = shared.latent_upscale_default_mode
        return result

    sample_hr_pass.vae_utils = True
    p.sample_hr_pass = sample_hr_pass


class NeoVAEUtils(scripts.Script):
    sorting_priority = 15

    def title(self):
        return "VAE Utils"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with InputAccordion(False, label=self.title()) as enabled:
            with gr.Row():
                #   allow_custom_value: an infotext written by an older version may name a
                #   file that is no longer listed; the generation then says so and carries on
                vae_name = gr.Dropdown(
                    value=NONE,
                    choices=choices(),
                    label="Decoder VAE",
                    info="upscaling decoders only; one marked (download) is fetched when selected",
                    allow_custom_value=True,
                )
                refresh = ToolButton(value=refresh_symbol, tooltip="Refresh the list of upscaling decoders")

            with gr.Row():
                mode = gr.Radio(value=MODE_NORMAL, choices=(MODE_NORMAL, MODE_UPSCALE), label="Output", info="whether to keep the extra resolution")
                downscale_filter = gr.Dropdown(
                    value=upscale_vae.DEFAULT_FILTER,
                    choices=upscale_vae.DOWNSCALE_FILTERS,
                    label="Downscale filter",
                    info="bilinear is balanced, gaussian cleanest, lanczos sharpest",
                )

            with gr.Row():
                gaussian_sigma = gr.Slider(
                    value=upscale_vae.GAUSSIAN_SIGMA,
                    minimum=0.3,
                    maximum=0.8,
                    step=0.05,
                    label="Gaussian blur",
                    info="higher = smoother, less grain (gaussian filter only)",
                )
                linear_light = gr.Checkbox(value=False, label="Downscale in linear light", info="average photons rather than sRGB values")

            with gr.Row():
                hff = gr.Slider(
                    value=DEFAULT_HFF,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    label="Upscaler detail",
                    info="latent upscalers only, Hires. fix included: target amount of fine detail; 0 = the model decides",
                )
                guidance = gr.Slider(
                    value=DEFAULT_GUIDANCE,
                    minimum=1.0,
                    maximum=2.0,
                    step=0.1,
                    label="Upscaler guidance",
                    info="latent upscalers only: how strongly the detail setting is followed; 1 = off",
                )

            gr.Markdown(
                "**Wan 2.1 latent space** (**Krea 2**, Qwen-Image, Wan): an upscaling VAE replaces the decoder, "
                "or a Wan 2.1 latent upscaler doubles the latent. "
                "**FLUX.2 latent space** (**MOSS-Image**, FLUX.2): a FLUX.2 latent upscaler doubles the latent. "
                "After a latent upscaler, the checkpoint's own VAE decodes at the larger size. "
                "The checkpoint's own VAE still does all encoding. "
                "A latent upscaler is also listed in *Hires. fix* → *Upscaler* as **Latent (file name)**; that works whether VAE Utils is enabled or not. "
                "Do **not** select any of these files in *VAE / Text Encoder* — they fail to load there."
            )

        def do_refresh():
            sd_vae.refresh_vae_list()
            return gr.update(choices=choices())

        def on_select(name: str):
            """A pick by hand: download the decoder if it is missing, and set the output
            mode that suits its kind."""
            decoder = catalog.find(sd_vae.vae_dict, name)
            if decoder is None:
                return gr.update(), gr.update()

            if decoder.path is None:
                gr.Info(f"VAE Utils: downloading {decoder.name} ({round(decoder.download.size / 1e6)} MB); progress is in the console")
                try:
                    fetch(decoder)
                except Exception as e:
                    logger.error(f"VAE Utils: could not download {decoder.name}\n{e}")
                    gr.Warning(f"VAE Utils: could not download {decoder.name}; see the console")
                    return gr.update(), gr.update()
                gr.Info(f"VAE Utils: {decoder.name} is ready")

            natural = MODE_UPSCALE if decoder.kind == catalog.KIND_LATENT_UPSCALER else MODE_NORMAL
            return gr.update(choices=choices()), gr.update(value=natural)

        refresh.click(fn=do_refresh, outputs=[vae_name], show_progress=False)
        #   `input`, not `change`: pasting an infotext must neither start a download nor
        #   overwrite the output mode that was pasted with it
        vae_name.input(fn=on_select, inputs=[vae_name], outputs=[vae_name, mode])

        self.infotext_fields = [
            (vae_name, "vae_utils_vae"),
            (mode, "vae_utils_mode"),
            (downscale_filter, "vae_utils_filter"),
            (gaussian_sigma, "vae_utils_sigma"),
            (linear_light, "vae_utils_linear"),
            (hff, "vae_utils_hff"),
            (guidance, "vae_utils_guidance"),
        ]

        return enabled, vae_name, mode, downscale_filter, gaussian_sigma, linear_light, hff, guidance

    def process(
        self,
        p: StableDiffusionProcessing,
        enabled: bool = False,
        vae_name: str = NONE,
        mode: str = MODE_NORMAL,
        downscale_filter: str = upscale_vae.DEFAULT_FILTER,
        gaussian_sigma: float = upscale_vae.GAUSSIAN_SIGMA,
        linear_light: bool = False,
        hff: float = DEFAULT_HFF,
        guidance: float = DEFAULT_GUIDANCE,
        *args,
    ):
        """A latent upscaler picked as the Hires. fix upscaler works whether or not VAE
        Utils is enabled: it was selected there, not here."""
        install_hires_upscaler(p, hff, guidance)

    @torch.inference_mode()
    def process_before_every_sampling(
        self,
        p: StableDiffusionProcessing,
        enabled: bool,
        vae_name: str,
        mode: str,
        downscale_filter: str,
        gaussian_sigma: float,
        linear_light: bool,
        hff: float = DEFAULT_HFF,
        guidance: float = DEFAULT_GUIDANCE,
        **kwargs,
    ):
        """Swap in the upscaling decoder, or get the latent upscaler ready.

        Forge resets `forge_objects` from `forge_objects_after_applying_lora` right
        before calling this hook, for every pass, so the swap is scoped to the pass
        that follows and never needs to be undone.
        """
        sd_model = p.sd_model
        restore(sd_model)  # also cleans up after a previous run that was interrupted
        p.vae_utils_latent_upscaler = None

        if not enabled or vae_name in (None, NONE):
            return

        decoder = resolve(vae_name)
        if decoder is None:
            return

        if decoder.kind == catalog.KIND_LATENT_UPSCALER:
            #   the latent is upscaled once, after the last sampling pass: see post_sample
            expected, label = latent_upscale.LATENT_SPACES[decoder.latent_space]
            if latent_upscale.latent_format_name(sd_model) != expected:
                logger.error(f"VAE Utils: {vae_name} upscales {label} latents, which the loaded checkpoint does not use; skipping")
                return
            p.vae_utils_latent_upscaler = decoder
            return

        if not getattr(sd_model, "is_wan", False):
            logger.error(f"VAE Utils: {vae_name} decodes the Wan latent space, which the loaded checkpoint does not use; skipping")
            return

        try:
            vae = upscale_vae.get(decoder.path)
        except Exception as e:
            logger.error(f"VAE Utils: failed to load {vae_name}\n{e}")
            return

        source = sd_model.forge_objects.vae

        if source.latent_channels != vae.latent_channels:
            logger.error(f"VAE Utils: {vae_name} has {vae.latent_channels} latent channels, but the checkpoint uses {source.latent_channels}; skipping")
            return

        downscale = 1 if mode == MODE_UPSCALE else vae.upscale_factor

        #   inpainting composites the result back into the original image at its
        #   original size, so the extra resolution cannot survive that path
        if downscale == 1 and getattr(p, "overlay_images", None):
            logger.warning("VAE Utils: inpainting requires a normally sized image; downscaling instead")
            downscale = vae.upscale_factor

        vae.configure(source, downscale, downscale_filter, sd_model.model_config.latent_format, gaussian_sigma, linear_light)
        sd_model.forge_objects.vae = vae

        downscaling = downscale > 1
        p.extra_generation_params.update(
            {
                "vae_utils_vae": vae_name,
                "vae_utils_mode": MODE_UPSCALE if downscale == 1 else MODE_NORMAL,
                "vae_utils_filter": vae.downscale_filter if downscaling else None,
                "vae_utils_sigma": f"{vae.gaussian_sigma:g}" if downscaling and vae.downscale_filter == "gaussian" else None,
                "vae_utils_linear": True if downscaling and vae.linear_light else None,
                "vae_utils_scale": f"{vae.output_scale:g}x" if vae.output_scale != 1 else None,
            }
        )

    @torch.inference_mode()
    def post_sample(
        self,
        p: StableDiffusionProcessing,
        ps: scripts.PostSampleArgs,
        enabled: bool,
        vae_name: str,
        mode: str,
        downscale_filter: str,
        gaussian_sigma: float,
        linear_light: bool,
        hff: float = DEFAULT_HFF,
        guidance: float = DEFAULT_GUIDANCE,
        *args,
    ):
        """Run the latent upscaler on the finished latent, before the VAE decodes it."""
        decoder: catalog.Decoder | None = getattr(p, "vae_utils_latent_upscaler", None)
        if not enabled or decoder is None:
            return

        samples = ps.samples
        channels = p.sd_model.forge_objects.vae.latent_channels

        if getattr(samples, "already_decoded", False) or not isinstance(samples, torch.Tensor):
            logger.warning("VAE Utils: another extension has already decoded the latent; skipping the latent upscaler")
            return
        if (other := pixel_decoder_enabled(p)) is not None:
            logger.warning(f"VAE Utils: {other} is enabled and decodes the latent itself; skipping the latent upscaler")
            return
        if samples.ndim not in (4, 5) or samples.shape[1] != channels:
            logger.error(f"VAE Utils: expected a latent of [batch, {channels}, (frames,) height, width], got {tuple(samples.shape)}; skipping the latent upscaler")
            return

        hff_value = float(hff) if hff and hff > 0 else None
        seeds = [int(seed) for seed in (getattr(p, "seeds", None) or p.all_seeds or [0])]
        device = memory_management.get_torch_device()

        try:
            upscaler = latent_upscale.get(decoder.path, device)
            upscaled = latent_upscale.upscale(
                upscaler,
                samples,
                seeds,
                hff_value,
                guidance,
                device,
                interrupted=lambda: state.interrupted or state.skipped,
                latent_format=p.sd_model.model_config.latent_format,
            )
        except Exception as e:
            kind = "ran out of memory" if memory_management.is_oom(e) else "failed"
            logger.error(f"VAE Utils: the latent upscaler {kind}; decoding at the normal size\n{e}")
            return

        if upscaled is None:  # interrupted
            return

        ps.samples = upscaled

        downscale = 1 if mode == MODE_UPSCALE else decoder.scale

        #   inpainting composites the result back into the original image at its
        #   original size, so the extra resolution cannot survive that path
        if downscale == 1 and getattr(p, "overlay_images", None):
            logger.warning("VAE Utils: inpainting requires a normally sized image; downscaling instead")
            downscale = decoder.scale

        downscaling = downscale > 1
        if downscaling:
            objects = p.sd_model.forge_objects
            objects.vae = upscale_vae.with_downscale(objects.vae, downscale, downscale_filter, gaussian_sigma, linear_light)

        resolved_filter = downscale_filter if downscale_filter in upscale_vae.DOWNSCALE_FILTERS else upscale_vae.DEFAULT_FILTER
        p.extra_generation_params.update(
            {
                "vae_utils_vae": vae_name,
                "vae_utils_mode": MODE_NORMAL if downscaling else MODE_UPSCALE,
                "vae_utils_filter": resolved_filter if downscaling else None,
                "vae_utils_sigma": f"{float(gaussian_sigma):g}" if downscaling and resolved_filter == "gaussian" else None,
                "vae_utils_linear": True if downscaling and linear_light else None,
                "vae_utils_hff": f"{hff_value:g}" if hff_value is not None else 0,
                "vae_utils_guidance": f"{float(guidance):g}" if guidance != DEFAULT_GUIDANCE else None,
                "vae_utils_scale": None if downscaling else f"{decoder.scale}x",
            }
        )

    def postprocess(self, p: StableDiffusionProcessing, processed, *args):
        restore(p.sd_model)
        if getattr(vars(p).get("sample_hr_pass"), "vae_utils", False):
            del p.sample_hr_pass  # it holds the processing object
