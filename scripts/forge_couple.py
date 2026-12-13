import math
import re
from base64 import b64decode
from io import BytesIO
from json import dumps
from typing import TYPE_CHECKING, Callable

from PIL import Image

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing as P

from lib_couple import settings  # noqa
from lib_couple.attention_couple import AttentionCouple
from lib_couple.gr_version import js
from lib_couple.logging import logger
from lib_couple.mapping import (
    advanced_mapping,
    basic_mapping,
    empty_tensor,
    is_native,
    mask_mapping,
    model_kind,
)
from lib_couple.tile_funcs import calculate_tiles
from lib_couple.ui import couple_ui
from lib_couple.ui_funcs import validate_mapping

try:
    from lib_couple.anima import AttentionCoupleAnima
except ImportError:
    is_neo = False
else:
    is_neo = True

from modules import scripts, shared

VERSION = "7.1.0"

UI_CACHES: dict[bool, tuple[list, Callable]] = {}


def prepare_masks(mapping):
    """Snapshot UI/API masks before sampling so later UI changes cannot shift prompt indices."""
    if not isinstance(mapping, list) or not mapping:
        raise ValueError("Expected at least one mask")
    layers = []
    for row in mapping:
        if not isinstance(row, dict):
            raise ValueError("Expected mask and weight")
        weight = float(row.get("weight"))
        mask = row.get("mask")
        if isinstance(mask, str):
            with Image.open(BytesIO(b64decode(mask))) as image:
                mask = image.convert("L")
        if not isinstance(mask, Image.Image) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Expected an image and a finite nonnegative weight")
        layers.append({"mask": mask, "weight": weight})
    return layers


class ForgeCouple(scripts.Script):

    def __init__(self):
        self.is_img2img = False
        self.couples = None
        self.mapping = None
        self.get_mask = lambda: None
        self.is_hr = False

        self.valid = False

        self.tile_idx: int
        self.tiles: list[str] = []

    def title(self):
        return "Forge Couple"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        self.is_img2img = is_img2img
        if is_img2img in UI_CACHES:
            comps, func = UI_CACHES[is_img2img]
        else:
            comps, func = couple_ui(self, is_img2img, f"{self.title()} v{VERSION}")
            UI_CACHES[is_img2img] = (comps, func)
        self.get_mask = func
        return comps

    def after_component(self, component, **kwargs):
        if (elem_id := kwargs.get("elem_id", None)) is not None:
            if elem_id in ("txt2img_width", "txt2img_height"):
                component.change(None, **js('() => { ForgeCouple.preview("t2i"); }'))
            elif elem_id in ("img2img_width", "img2img_height"):
                component.change(None, **js('() => { ForgeCouple.preview("i2i"); }'))

    def setup(self, p, *args, **kwargs):
        self.is_hr = False
        if not self.is_img2img or getattr(shared.opts, "fc_no_tile", False):
            return

        if calculate_tiles(self, (p, *args)) is None:
            self.invalidate(p)

        self.tile_idx = -1

    def before_process(self, p, *args, **kwargs):
        if not self.tiles:
            return

        self.tile_idx += 1
        p.prompt = self.tiles[self.tile_idx]
        debug: bool = args[-1]

        if debug:
            print("")
            logger.info(f"[Tile Debug]\n{p.prompt}\n")

    def before_hr(self, p: "P", *args, **kwargs):
        self.is_hr = True
        if is_neo and p.sd_model.model_config.huggingface_repo.endswith("Anima"):
            AttentionCoupleAnima.unpatch()

    def _is_tile(self) -> bool:
        return self.is_img2img and len(self.tiles) > 0

    @staticmethod
    def parse_common_prompt(
        prompt: str,
        brackets: tuple[str],
        def_in_prompt: bool,
    ) -> str:
        common_prompts: dict[str, str] = {}
        op, cs = brackets

        pattern = rf"{op}([^{op}{cs}]+?):([^{op}{cs}]+?){cs}"
        matches = list(re.finditer(pattern, prompt))
        for m in matches:
            key: str = m.group(1).strip()
            val: str = m.group(2).strip()
            prompt = prompt.replace(m.group(0), val if def_in_prompt else "")
            common_prompts.update({key: val})

        pattern = rf"{op}([^{op}{cs}]+?){cs}"
        matches = list(re.finditer(pattern, prompt))
        for m in matches:
            key: str = m.group(1).strip()
            if key in common_prompts:
                prompt = prompt.replace(m.group(0), common_prompts[key])

        return prompt

    def invalidate(self, p, interrupt=False):
        self.couples = None
        self.valid = False
        p.extra_generation_params.update({"forge_couple": "ERROR"})
        if interrupt and shared.opts.fc_do_interrupt:
            shared.state.interrupt()

    def after_extra_networks_activate(
        self,
        p: "P",
        enable: bool,
        disable_hr: bool,
        mode: str,
        separator: str,
        direction: str,
        background: str,
        background_weight: float,
        mapping: list,
        common_parser: str,
        common_debug: bool,
        def_in_prompt: bool,
        *args,
        **kwargs,
    ):
        self.couples = None
        self.valid = False
        self.mapping = None
        if not enable:
            return

        if self._is_tile():
            return

        separator = separator.replace("\\n", "\n").replace("\\t", " ")
        if not separator.strip():
            separator = "\n"

        prompts: str = kwargs["prompts"][0]

        if common_parser in ("{ }", "< >"):
            prompts = self.parse_common_prompt(
                prompts,
                common_parser.split(" "),
                def_in_prompt,
            )
            if common_debug:
                print("")
                logger.info(f"[Common Prompts Debug]\n{prompts}\n")

        couples: list[str] = [chunk.strip() for chunk in prompts.split(separator)]

        while couples and not couples[-1]:
            couples.pop()

        if background not in ("None", "First Line", "Last Line") or (
            background != "None" and (
                type(background_weight) not in (float, int) or not math.isfinite(background_weight)
            )
        ):
            logger.error("Invalid Global Effect")
            self.invalidate(p)
            return

        if mode == "Mask":
            try:
                mapping = prepare_masks(self.get_mask() or mapping)
            except (TypeError, ValueError, OSError, Image.DecompressionBombError) as exc:
                logger.error("Invalid Mask mapping: %s", exc)
                self.invalidate(p)
                return
        elif mode == "Advanced":
            if not validate_mapping(mapping, True):
                logger.error("Invalid Advanced mapping")
                self.invalidate(p)
                return
        elif mode != "Basic":
            logger.error("Invalid Region Assignment")
            self.invalidate(p)
            return

        required = (2 if mode == "Basic" else len(mapping)) + int(background != "None")
        if len(couples) < required or (mode != "Basic" and len(couples) != required):
            logger.error("Prompt and region count mismatch [%d / %d] including Global Effect", len(couples), required)
            self.invalidate(p)
            return

        # ===== Infotext =====
        fc_param: dict = {}

        fc_param["forge_couple"] = True
        fc_param["forge_couple_compatibility"] = disable_hr
        fc_param["forge_couple_mode"] = mode
        fc_param["forge_couple_separator"] = separator.replace("\n", "\\n")
        if mode == "Basic":
            fc_param["forge_couple_direction"] = direction
        if mode == "Advanced":
            fc_param["forge_couple_mapping"] = dumps(mapping)
        fc_param["forge_couple_background"] = background
        fc_param["forge_couple_background_weight"] = background_weight
        fc_param["forge_couple_common_parser"] = common_parser
        fc_param["forge_couple_def_in_prompt"] = def_in_prompt

        p.extra_generation_params.update(fc_param)
        # ===== Infotext =====

        self.mapping = mapping
        self.couples = couples
        self.valid = True

    def before_process_batch(self, p: "P", *args, **kwargs):
        if is_neo and p.sd_model.model_config.huggingface_repo.endswith("Anima"):
            AttentionCoupleAnima.unpatch()

    def process_before_every_sampling(
        self,
        p: "P",
        enable: bool,
        disable_hr: bool,
        mode: str,
        separator: str,
        direction: str,
        background: str,
        background_weight: float,
        mapping: list,
        *args,
        **kwargs,
    ):
        if (not enable) or (self.couples is None) or (not self.valid):
            return

        if self._is_tile():
            return

        if disable_hr and self.is_hr:
            return

        if getattr(p, "_ad_inner", False):
            return

        # ===== Init =====
        family = model_kind(p.sd_model)
        native = is_native(p.sd_model) and family in ("Anima", "Krea2")
        mapping = self.mapping
        WIDTH: int = p.hr_upscale_to_x if self.is_hr else p.width
        HEIGHT: int = p.hr_upscale_to_y if self.is_hr else p.height
        IS_HORIZONTAL: bool = direction == "Horizontal"
        NO_BACKGROUND: bool = background == "None"

        LINE_COUNT: int = len(self.couples)

        BG_WEIGHT: float = 0.0 if NO_BACKGROUND else max(0.1, background_weight)

        if mode == "Basic":
            TILE_COUNT: int = LINE_COUNT - int(not NO_BACKGROUND)
            TILE_WEIGHT: float = 1.25 if NO_BACKGROUND else 1.0
            TILE_SIZE: int = (
                (WIDTH if IS_HORIZONTAL else HEIGHT) - 1
            ) // TILE_COUNT + 1
        # ===== Init =====

        # ===== Tiles =====
        try:
            match mode:
                case "Basic":
                    fc_args = basic_mapping(
                        p.sd_model,
                        self.couples,
                        WIDTH,
                        HEIGHT,
                        LINE_COUNT,
                        IS_HORIZONTAL,
                        background,
                        TILE_SIZE,
                        TILE_WEIGHT,
                        BG_WEIGHT,
                    )

                case "Mask":
                    fc_args = mask_mapping(
                        p.sd_model,
                        self.couples,
                        WIDTH,
                        HEIGHT,
                        LINE_COUNT,
                        mapping,
                        background,
                        BG_WEIGHT,
                    )

                case "Advanced":
                    fc_args = advanced_mapping(
                        p.sd_model, self.couples, WIDTH, HEIGHT, mapping, background, BG_WEIGHT
                    )
        finally:
            if native:
                from modules_forge import dynamic_vram

                dynamic_vram.after_stage()
        # ===== Tiles =====

        assert len(fc_args.keys()) // 2 == LINE_COUNT

        unet = p.sd_model.forge_objects.unet
        base_mask = empty_tensor(HEIGHT, WIDTH)

        if native:
            # the native hires pass reuses this unet without before_hr: the wrapper tells it apart by the latent size
            shape = getattr(kwargs.get("x", None), "shape", None)
            latent_size = tuple(shape[-2:]) if shape else (HEIGHT // 8, WIDTH // 8)
            if family == "Krea2":
                from lib_couple.krea import AttentionCoupleKrea

                blend = getattr(shared.opts, "fc_krea_blend", 0.25)
                patched_unet = AttentionCoupleKrea.patch_dit(unet, fc_args, disable_hr, latent_size, blend)
            else:
                from lib_couple.reforge_dit import AttentionCoupleReForge

                patched_unet = AttentionCoupleReForge.patch_dit(
                    unet, base_mask, fc_args, disable_hr, latent_size
                )
        elif is_neo and p.sd_model.model_config.huggingface_repo.endswith("Anima"):
            patched_unet = AttentionCoupleAnima.patch_dit(
                unet, base_mask, WIDTH, HEIGHT, fc_args
            )
        else:
            patched_unet = AttentionCouple.patch_unet(unet, base_mask, fc_args)

        if patched_unet is None:
            self.invalidate(p, interrupt=True)
        else:
            p.sd_model.forge_objects.unet = patched_unet
