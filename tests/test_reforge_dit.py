"""
lib_couple/reforge_dit.py on a small predict2.Attention, without a model, on CPU

Run from the reForge folder (it needs its comfy package), always on CPU:
    python -m unittest discover -s extensions/sd-forge-couple/tests
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from comfy.cli_args import args as comfy_args

    comfy_args.cpu = True
    import comfy.ops
    from comfy.ldm.cosmos.predict2 import Attention, torch_attention_op
    from comfy.patcher_extension import WrapperExecutor, WrappersMP
except ImportError:
    comfy = None
else:
    from lib_couple.attention_masks import get_dit_mask, lcm_for_list
    from lib_couple.reforge_dit import AttentionCoupleReForge

D, H, DH, DC = 32, 4, 8, 24  # x_dim, heads, head_dim, context_dim
HP, WP = 3, 4  # patch grid
S = HP * WP
N = 2  # rows per chunk of cond_or_uncond
DT = torch.float64


class FakePatcher:
    def __init__(self):
        self.wrappers = {}
        self.model_options = {"transformer_options": {}}

    def clone(self):
        return FakePatcher()

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = Attention(D, DC, n_heads=H, head_dim=DH, dtype=DT, operations=comfy.ops.disable_weight_init)


class DiT(torch.nn.Module):
    """the cross attention of each block over the same image tokens, stacked"""

    patch_spatial = 2
    patch_temporal = 1

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])
        self.tokens = None
        self.fail = False
        with torch.no_grad():
            for name, p in self.named_parameters():
                p.copy_(torch.rand_like(p) + 0.5 if "norm" in name else torch.randn_like(p) * 0.3)

    def forward(self, x, timesteps, context, fps=None, padding_mask=None, wrappers=(), **kwargs):
        executor = WrapperExecutor.new_class_executor(self._forward, self, list(wrappers))
        return executor.execute(x, timesteps, context, fps, padding_mask, **kwargs)

    def _forward(self, x, timesteps, context, fps=None, padding_mask=None, transformer_options={}):
        if self.fail:
            raise RuntimeError("fail")
        to = transformer_options
        return torch.stack([b.cross_attn(self.tokens, context, transformer_options=to) for b in self.blocks])


@unittest.skipIf(comfy is None, "needs the comfy package of reForge")
class TestAttentionCoupleReForge(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.dit = DiT()
        self.size = (HP * 16, WP * 16)  # image size of the masks
        self.latent = torch.zeros(2 * N, 16, 1, HP * 2, WP * 2, dtype=DT)
        self.dit.tokens = torch.randn(2 * N, S, D, dtype=DT)

    def patch(self, regions, disable_hr=True):
        """regions: [(context (1, L, DC), mask (h, w))]"""
        kwargs = {}
        for i, (ctx, mask) in enumerate(regions, 1):
            kwargs[f"cond_{i}"] = [[ctx, {}]]
            kwargs[f"mask_{i}"] = mask.unsqueeze(0)
        base_mask = torch.zeros(self.size).unsqueeze(0)
        m = AttentionCoupleReForge.patch_dit(FakePatcher(), base_mask, kwargs, disable_hr, tuple(self.latent.shape[-2:]))
        self.assertEqual(m.model_options["transformer_options"]["eager_reason"], "Forge Couple")
        return m.wrappers[WrappersMP.DIFFUSION_MODEL]["forge_couple"]

    def run_dit(self, context, cond_or_uncond, wrappers=(), latent=None):
        latent = self.latent if latent is None else latent
        to = {"cond_or_uncond": cond_or_uncond}
        with torch.inference_mode():
            return self.dit(latent, None, context, wrappers=wrappers, transformer_options=to)

    def assert_restored(self):
        for b in self.dit.blocks:
            self.assertIs(b.cross_attn.attn_op, torch_attention_op)

    def test_full_region_is_identity(self):
        ctx_c, ctx_u = torch.randn(1, 8, DC, dtype=DT), torch.randn(1, 8, DC, dtype=DT)
        context = torch.cat([ctx_c.expand(N, -1, -1), ctx_u.expand(N, -1, -1)])
        wrappers = self.patch([(ctx_c, torch.ones(self.size))])

        ref = self.run_dit(context, [0, 1])
        out = self.run_dit(context, [0, 1], wrappers)
        self.assert_restored()
        self.assertTrue(torch.equal(out[:, N:], ref[:, N:]), "uncond rows changed")
        self.assertLess((out - ref).abs().max().item(), 1e-12)

    def test_uncond_first_and_cfg1(self):
        ctx_c, ctx_u = torch.randn(1, 8, DC, dtype=DT), torch.randn(1, 8, DC, dtype=DT)
        other = torch.randn(1, 16, DC, dtype=DT)
        wrappers = self.patch([(other, torch.ones(self.size))])

        context = torch.cat([ctx_u.expand(N, -1, -1), ctx_c.expand(N, -1, -1)])
        ref = self.run_dit(context, [1, 0])
        out = self.run_dit(context, [1, 0], wrappers)
        self.assertTrue(torch.equal(out[:, :N], ref[:, :N]), "uncond rows changed")
        self.assertFalse(torch.equal(out[:, N:], ref[:, N:]), "cond rows did not change")

        self.dit.tokens = self.dit.tokens[:N]
        latent = self.latent[:N]
        only_c = ctx_c.expand(N, -1, -1)
        ref = self.run_dit(only_c, [0], latent=latent)
        out = self.run_dit(only_c, [0], wrappers, latent=latent)
        self.assertFalse(torch.equal(out, ref), "CFG 1 did not change")
        only_u = ctx_u.expand(N, -1, -1)
        ref = self.run_dit(only_u, [1], latent=latent)
        out = self.run_dit(only_u, [1], wrappers, latent=latent)
        self.assertTrue(torch.equal(out, ref), "uncond only call changed")

    def test_matches_neo(self):
        """the algebra of lib_couple/anima.py (Neo): contexts stacked in the batch to the LCM of their lengths"""
        lengths = (8, 8, 16)  # batch context, region 1, region 2
        ctx_c, ctx_u = torch.randn(1, lengths[0], DC, dtype=DT), torch.randn(1, lengths[0], DC, dtype=DT)
        conds = [torch.randn(1, L, DC, dtype=DT) for L in lengths[1:]]
        h, w = self.size
        left = torch.zeros(self.size)
        left[:, : w // 2 + 5] = 1.0
        right = torch.zeros(self.size)
        right[:, w // 3 :] = 0.7
        right[: h // 2] = 1.0
        wrappers = self.patch([(conds[0], left), (conds[1], right)])

        context = torch.cat([ctx_c.expand(N, -1, -1), ctx_u.expand(N, -1, -1)])
        plain = self.run_dit(context, [0, 1])
        out = self.run_dit(context, [0, 1], wrappers)
        self.assert_restored()
        self.assertTrue(torch.equal(out[:, N:], plain[:, N:]), "uncond rows changed")

        mask = torch.stack([torch.zeros(self.size), left, right]).unsqueeze(1)
        mask = mask / mask.sum(dim=0, keepdim=True)
        mask = get_dit_mask(mask, S, w, h, patch_size=DiT.patch_spatial).to(DT)
        lcm = lcm_for_list(list(lengths))
        stacked = torch.cat([c.repeat(N, lcm // c.shape[1], 1) for c in conds])
        x_chunks, c_chunks = self.dit.tokens.chunk(2), context.chunk(2)
        with torch.inference_mode():
            for i, b in enumerate(self.dit.blocks):
                x_in = torch.cat([x_chunks[0].repeat(3, 1, 1), x_chunks[1]])
                c_in = torch.cat([c_chunks[0].repeat(1, lcm // lengths[0], 1), stacked, c_chunks[1].repeat(1, lcm // lengths[0], 1)])
                res = b.cross_attn(x_in, c_in)
                cond = (res[: 3 * N].view(3, N, S, -1) * mask).sum(0)
                ref = torch.cat([cond, res[3 * N :]])
                self.assertLess((out[i] - ref).abs().max().item(), 1e-10)

    def test_hires_and_restore(self):
        ctx_c, ctx_u = torch.randn(1, 8, DC, dtype=DT), torch.randn(1, 8, DC, dtype=DT)
        other = torch.randn(1, 8, DC, dtype=DT)
        context = torch.cat([ctx_c.expand(N, -1, -1), ctx_u.expand(N, -1, -1)])
        half = torch.zeros(self.size)
        half[:, : self.size[1] // 2] = 1.0
        regions = [(other, half), (ctx_c, 1.0 - half)]

        # a latent of another size is the hires pass: untouched with Compatibility on, the regions on its own grid if off
        hires = torch.zeros(2 * N, 16, 1, HP * 4, WP * 4, dtype=DT)
        self.dit.tokens = torch.randn(2 * N, 4 * S, D, dtype=DT)
        ref = self.run_dit(context, [0, 1], latent=hires)
        out = self.run_dit(context, [0, 1], self.patch(regions, disable_hr=True), latent=hires)
        self.assertTrue(torch.equal(out, ref))
        out = self.run_dit(context, [0, 1], self.patch(regions, disable_hr=False), latent=hires)
        self.assertFalse(torch.equal(out[:, :N], ref[:, :N]))
        self.assertTrue(torch.equal(out[:, N:], ref[:, N:]))

        self.dit.fail = True
        with self.assertRaises(RuntimeError):
            self.run_dit(context, [0, 1], self.patch(regions), latent=self.latent)
        self.assert_restored()

    def test_unfilled_mask(self):
        part = torch.zeros(self.size)
        part[:, :4] = 1.0
        kwargs = {"cond_1": [[torch.zeros(1, 8, DC), {}]], "mask_1": part.unsqueeze(0)}
        base_mask = torch.zeros(self.size).unsqueeze(0)
        self.assertIsNone(AttentionCoupleReForge.patch_dit(FakePatcher(), base_mask, kwargs, True, (6, 8)))


if __name__ == "__main__":
    unittest.main()
