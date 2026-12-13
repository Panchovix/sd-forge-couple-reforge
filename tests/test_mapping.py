"""Preflight and region geometry without loading the WebUI or any models."""

import base64
import io
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from PIL import Image

from lib_couple.attention_masks import get_mask, get_dit_mask
from lib_couple.ui_funcs import DEFAULT_MAPPING, on_entry, validate_mapping
from lib_couple.mapping import advanced_mapping, mask_mapping
from lib_couple.tile_funcs import calculate_tiles

# Limit stubs to WebUI entry points. Use the actual parser and all mapping functions.
shared = NS(opts=NS(fc_do_interrupt=True), state=Mock())
with patch.dict(sys.modules, {
    "modules.scripts": NS(Script=object),
    "modules.shared": shared,
    "modules.devices": NS(device="cpu", dtype=torch.float32),
    "lib_couple.ui": NS(couple_ui=None),
    "lib_couple.settings": NS(),
    "backend.nn.anima": NS(SelfCrossAttention=object),
}):
    from scripts.forge_couple import ForgeCouple
    from lib_couple.anima import _pad_seq_to_512


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.p = NS(extra_generation_params={}, prompt="")
        self.script = ForgeCouple()
        self.script.is_img2img = False
        self.script.get_mask = lambda: None
        shared.state.reset_mock()
        self.sd_model = NS(is_sdxl=False, is_sd1=True, get_learned_conditioning=lambda prompts: prompts[0])

    def args(self, mode, mapping, bg="None", sep=""):
        return (self.p, True, True, mode, sep, "Horizontal", bg, 0.5, mapping, "{ }", False, True)

    def test_preflight_invalidates_without_interrupt(self):
        for bad in (None, [], {}, [None], [[1]], [[0, 1, 0, 1, 1, 2]], [[0, 1, 0, 1, None]],
                    [[0, 1, 0, 1, float("nan")]], [[0, 1, 0, 1, -1]], [[0, 0, 0, 1, 1]]):
            self.assertFalse(validate_mapping(bad))
            for mode in ("Advanced", "Mask"):
                self.script.after_extra_networks_activate(*self.args(mode, bad), prompts=["p"])
                self.assertFalse(self.script.valid)
                self.assertIsNone(self.script.couples)
                self.assertEqual(self.p.extra_generation_params["forge_couple"], "ERROR")
        for text in ("null", "[null]", "{", "[[0,1,0,1,NaN]]"):
            self.assertEqual(on_entry(text), [])
        for bad in ({"mask": "invalid", "weight": 1}, {"mask": Image.new("L", (1, 1)), "weight": "inf"}):
            self.script.after_extra_networks_activate(*self.args("Mask", [bad]), prompts=["p"])
            self.assertFalse(self.script.valid)
        shared.state.interrupt.assert_not_called()

    def test_trailing_and_internal_blanks(self):
        self.script.after_extra_networks_activate(*self.args("Basic", [], sep="|"), prompts=["{a: red}||{a} cat| |"])
        self.assertEqual(self.script.couples, ["red", "", "red cat"])
        self.script.after_extra_networks_activate(*self.args("Advanced", DEFAULT_MAPPING), prompts=["A\n B\n \n"])
        self.assertEqual(self.script.couples, ["A", "B"])
        self.script.after_extra_networks_activate(*self.args("Advanced", DEFAULT_MAPPING, "First Line"), prompts=["A\nB"])
        self.assertFalse(self.script.valid)
        self.assertIsNone(self.script.couples)
        shared.state.interrupt.assert_not_called()

    def test_global_and_tiles(self):
        self.script.is_img2img = True
        for bg, prompt, idx, expected in [
            ("First Line", "sky\nleft\nright\n", 1, ["sky\nleft", "sky\nright"]),
            ("Last Line", "left\nright\nsky\n", 3, ["left\nsky", "right\nsky"]),
        ]:
            self.p.prompt = prompt
            args = (*self.args("Advanced", DEFAULT_MAPPING, bg), True, 2, 1, 0.5, "", False)
            self.assertTrue(calculate_tiles(self.script, args))
            self.assertEqual(self.script.tiles, expected)
            self.assertEqual(self.p.extra_generation_params["forge_couple_background"], bg)
            out = advanced_mapping(self.sd_model, self.script.couples, 4, 2, DEFAULT_MAPPING, bg, 0.5)
            self.assertEqual(out[f"cond_{idx}"], [["sky"]])
            torch.testing.assert_close(out[f"mask_{idx}"], torch.full((1, 2, 4), 0.5))
            self.assertEqual(len(DEFAULT_MAPPING), 2)

    def test_api_mask_snapshot(self):
        buf = io.BytesIO()
        Image.new("L", (1, 1), 255).save(buf, format="PNG")
        mapping = [{"mask": base64.b64encode(buf.getvalue()).decode(), "weight": "2"}]
        self.script.after_extra_networks_activate(*self.args("Mask", mapping, "Last Line"), prompts=["cat\nsky\n"])
        self.assertTrue(self.script.valid)
        out = mask_mapping(self.sd_model, self.script.couples, 4, 2, 2, self.script.mapping, "Last Line", 0.5)
        self.assertTrue((out["mask_1"] == 2).all())
        self.assertTrue((out["mask_2"] == 0.5).all())

    def test_mask_token_counts(self):
        masks = torch.ones(2, 1, 32, 48)
        for n in (1, 5, 6, 7, 32):
            self.assertEqual(get_mask(masks, 3, n, (1, 4, 4, 6)).shape, (6, n, 1))
            for w in (8, 48):
                out = get_dit_mask(masks, n, w, 32)
                self.assertEqual(out.shape, (2, 1, n, 1))
                self.assertTrue((out == 1).all())

    def test_neo_padding(self):
        for n, padded in ((1, 512), (512, 512), (513, 1024)):
            x = torch.ones(2, n, 3)
            result = _pad_seq_to_512(x)
            self.assertEqual(result.shape, (2, padded, 3))
            self.assertTrue(result[:, n:].eq(0).all())
