"""
Attention Couple for Anima on the native path of reForge

Each region attends to its own context and the regions are mixed by mask before output_proj, which is linear:
the same result as lib_couple/anima.py without stacking the contexts in the batch
"""

import math

import torch
from einops import rearrange
from torch.nn.functional import interpolate

from comfy.ldm.modules.attention import AttentionTensorContainer
from comfy.patcher_extension import WrappersMP
from lib_couple.logging import logger


def _attend(op, q, k, v, transformer_options, preferred_attention):
    q, k, v = (AttentionTensorContainer(t) for t in (q, k, v))
    return op(
        q,
        k,
        v,
        transformer_options=transformer_options,
        preferred_attention=preferred_attention,
    )


def _region_kv(attn, context: torch.Tensor):
    k = rearrange(attn.k_proj(context), "b s (h d) -> b s h d", h=attn.n_heads)
    v = rearrange(attn.v_proj(context), "b s (h d) -> b s h d", h=attn.n_heads)
    return attn.k_norm(k), attn.v_norm(v)


def couple_attn_op(attn, orig_op, cond_or_uncond: list, weights, contexts: list):
    """attn_op of a cross_attn: the base attention for every row, then the masked sum of the regions for the cond rows"""

    def attn_op(q, k, v, transformer_options={}, preferred_attention=None):
        q, k, v = (t.take() if isinstance(t, AttentionTensorContainer) else t for t in (q, k, v))
        out = _attend(orig_op, q, k, v, transformer_options, preferred_attention)
        del k, v

        num_chunks = len(cond_or_uncond)
        outs = list(out.chunk(num_chunks, dim=0))
        q_chunks = q.chunk(num_chunks, dim=0)
        w = weights.to(out.dtype)
        kv = [_region_kv(attn, context) for context in contexts]

        for idx, kind in enumerate(cond_or_uncond):
            if kind != 0:
                continue
            n = q_chunks[idx].shape[0]
            mixed = outs[idx] * w[0]
            for (k_r, v_r), w_r in zip(kv, w[1:]):
                k_r = k_r.expand(n, -1, -1, -1).contiguous()
                v_r = v_r.expand(n, -1, -1, -1).contiguous()
                region = _attend(orig_op, q_chunks[idx], k_r, v_r, transformer_options, preferred_attention)
                mixed = mixed + region * w_r
            outs[idx] = mixed

        return torch.cat(outs, dim=0)

    return attn_op


class AttentionCoupleReForge:

    @staticmethod
    def patch_dit(model, base_mask, kwargs: dict, disable_hr: bool, latent_size: tuple):
        num_conds = len(kwargs) // 2 + 1

        mask = [base_mask] + [kwargs[f"mask_{i}"] for i in range(1, num_conds)]
        mask = torch.stack(mask, dim=0).float()

        if mask.sum(dim=0).min().item() <= 0.0:
            logger.error("Mask must be completely filled...")
            return None

        mask = mask / mask.sum(dim=0, keepdim=True)
        conds = [kwargs[f"cond_{i}"][0] for i in range(1, num_conds)]
        weights_cache, contexts_cache = {}, {}

        def region_weights(dm, x, device, dtype):
            t = math.ceil(x.shape[-3] / dm.patch_temporal) if x.ndim == 5 else 1
            h = math.ceil(x.shape[-2] / dm.patch_spatial)
            w = math.ceil(x.shape[-1] / dm.patch_spatial)
            key = (t, h, w, device, dtype)
            if key not in weights_cache:
                grid = interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)
                grid = grid.flatten(1).repeat(1, t).unsqueeze(-1)
                weights_cache[key] = grid.to(device=device, dtype=dtype)
            return weights_cache[key]

        def region_contexts(dm, device, dtype):
            # the same steps as Anima.extra_conds in comfy/model_base.py: LLM adapter, then padding to 512
            key = (device, dtype)
            if key not in contexts_cache:
                contexts = []
                for cond, extra in conds:
                    ids = extra.get("t5xxl_ids", None)
                    if ids is None:
                        contexts.append(cond.to(device=device, dtype=dtype))
                        continue
                    t5_weights = extra.get("t5xxl_weights", None)
                    if t5_weights is not None:
                        t5_weights = t5_weights.unsqueeze(0).unsqueeze(-1).to(cond)
                        t5_weights = t5_weights.to(device=device, dtype=dtype)
                    contexts.append(
                        dm.preprocess_text_embeds(
                            cond.to(device=device, dtype=dtype),
                            ids.unsqueeze(0).to(device=device),
                            t5xxl_weights=t5_weights,
                        )
                    )
                contexts_cache[key] = contexts
            return contexts_cache[key]

        def wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kw):
            cond_or_uncond = kw.get("transformer_options", {}).get("cond_or_uncond", None) or []
            hires = tuple(x.shape[-2:]) != tuple(latent_size)
            if context is None or 0 not in cond_or_uncond or (disable_hr and hires):
                return executor(x, timesteps, context, fps, padding_mask, **kw)

            dm = executor.class_obj
            weights = region_weights(dm, x, context.device, context.dtype)
            contexts = region_contexts(dm, context.device, context.dtype)

            attns = [block.cross_attn for block in dm.blocks]
            orig_ops = [attn.attn_op for attn in attns]
            try:
                for attn, orig_op in zip(attns, orig_ops):
                    attn.attn_op = couple_attn_op(attn, orig_op, cond_or_uncond, weights, contexts)
                return executor(x, timesteps, context, fps, padding_mask, **kw)
            finally:
                for attn, orig_op in zip(attns, orig_ops):
                    attn.attn_op = orig_op

        m = model.clone()
        m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "forge_couple", wrapper)
        m.model_options.setdefault("transformer_options", {})["eager_reason"] = "Forge Couple"
        return m
