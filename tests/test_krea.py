"""End-to-end CPU forwards on reForge's actual SingleStreamDiT with tiny random weights."""

import unittest

import torch

from test_reforge_dit import FakePatcher, comfy

if comfy is not None:
    from comfy.ldm.krea2.model import SingleStreamDiT
    from lib_couple.krea import AttentionCoupleKrea


@unittest.skipIf(comfy is None, "needs the comfy package of reForge")
class Krea(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.dm = SingleStreamDiT(features=32, tdim=16, txtdim=16, heads=2, kvheads=1, multiplier=2,
                                  layers=2, channels=4, txtlayers=2, txtheads=2, txtkvheads=1,
                                  operations=torch.nn, dtype=torch.float32)
        for p in self.dm.parameters():
            torch.nn.init.normal_(p, std=0.15)
        self.x = torch.randn(4, 4, 1, 5, 7)
        self.ctx = torch.randn(4, 4, 32)
        left = torch.zeros(1, 6, 8)
        left[:, :, :4] = 1
        self.regions = {"mask_1": left, "mask_2": 1 - left,
                        "cond_1": [[torch.randn(1, 2, 32), {}]], "cond_2": [[torch.randn(1, 3, 32), {}]]}

    def patch(self, disable_hr=True, blend=0.5):
        return AttentionCoupleKrea.patch_dit(FakePatcher(), self.regions, disable_hr, (5, 7), blend).wrappers

    @torch.inference_mode()
    def forward_model(self, kinds, wrappers=None, x=None, refs=None):
        options = {"cond_or_uncond": kinds, "wrappers": wrappers or {}}
        result = self.dm(self.x if x is None else x, torch.ones(4), self.ctx, ref_latents=refs,
                         transformer_options=options)
        self.assertNotIn("patches", options)
        self.assertTrue(result.isfinite().all())
        return result

    @torch.inference_mode()
    def test_text_boundary_and_output_tokens(self):
        # 2 + 3 text tokens, then a 3 x 4 image grid, cropped to the odd latent size.
        expected = []
        for i in (1, 2):
            ctx = self.regions[f"cond_{i}"][0][0].expand(4, -1, -1)
            expected.append(self.dm.txtmlp(self.dm.txtfusion(self.dm._unpack_context(ctx))))
        slices = []

        def check_text(inputs):
            torch.testing.assert_close(inputs["txt"], torch.cat(expected, dim=1))
            self.assertEqual(inputs["txt_ids"].shape, (4, 5, 3))
            return inputs

        def check_boundary(q, k, v, pe, attn_mask, extra_options):
            slices.append(extra_options["img_slice"])
            return {}

        def token_indices(module, args, output):
            return torch.arange(output.shape[1], dtype=output.dtype)[None, :, None].expand_as(output)

        options = {"cond_or_uncond": [0], "wrappers": self.patch(),
                   "patches": {"post_input": [check_text], "attn1_patch": [check_boundary]}}
        with self.dm.last.register_forward_hook(token_indices):
            result = self.dm(self.x, torch.ones(4), self.ctx, transformer_options=options)
        self.assertEqual(slices, [[5, 17]] * len(self.dm.blocks))
        tokens = torch.arange(5, 17, dtype=result.dtype).reshape(3, 4)
        pixels = tokens.repeat_interleave(2, 0).repeat_interleave(2, 1)[:5, :7]
        torch.testing.assert_close(result, pixels.expand_as(result))

    def test_mixed_cfg_and_isolation(self):
        for kinds in ([0, 1], [1, 0]):
            baseline = self.forward_model(kinds)
            out = self.forward_model(kinds, self.patch())
            torch.testing.assert_close(out.chunk(2)[kinds.index(1)], baseline.chunk(2)[kinds.index(1)])
            self.assertFalse(torch.allclose(out.chunk(2)[kinds.index(0)], baseline.chunk(2)[kinds.index(0)]))
            self.assertTrue(torch.equal(baseline, self.forward_model(kinds)))

    def test_regions_and_blend(self):
        out = self.forward_model([0], self.patch())
        self.assertFalse(torch.allclose(out, self.forward_model([0], self.patch(blend=0))))
        self.regions["mask_1"], self.regions["mask_2"] = self.regions["mask_2"], self.regions["mask_1"]
        self.assertFalse(torch.allclose(out, self.forward_model([0], self.patch())))

    def test_bypass(self):
        for kinds, x, refs in [([1], self.x, None), ([0], self.x, [self.x]), ([0], self.x.repeat(1, 1, 1, 2, 2), None)]:
            plain = self.forward_model(kinds, x=x, refs=refs)
            self.assertTrue(torch.equal(plain, self.forward_model(kinds, self.patch(), x, refs)))
        self.assertFalse(torch.equal(plain, self.forward_model([0], self.patch(False), x)))
