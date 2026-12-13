"""Krea 2 for reForge. Regional bias adapted from SillySilk, sd-forge-couple PR 148."""

import math

import torch
from comfy.ldm.modules.attention import attention_pytorch
from comfy.patcher_extension import WrappersMP

from . import krea_bias
from .logging import logger


class AttentionCoupleKrea:
    @staticmethod
    def patch_dit(model, regions, disable_hr, latent_size, blend):
        indices = range(1, len(regions) // 2 + 1)
        contexts = [regions[f"cond_{i}"][0][0] for i in indices]
        lengths = [ctx.shape[1] for ctx in contexts]
        spatial = torch.cat([regions[f"mask_{i}"] for i in indices]).float()
        globals_ = krea_bias.find_globals(spatial)
        cache = {}
        warned_ref = False

        def regional(executor, x, timesteps, context, options, kwargs):
            dm = executor.class_obj
            h, w = (math.ceil(dim / dm.patch) for dim in x.shape[-2:])
            gated_blocks = round(blend * len(dm.blocks))

            # SingleStreamDiT captures txtlen before post_input, then uses that
            # offset both for img_slice and the final image crop. Supply the full
            # length up front, but replace the joint fusion with isolated lines.
            joined = torch.cat([ctx.to(context) for ctx in contexts], dim=1).expand(x.shape[0], -1, -1)

            def join_text(inputs):
                txt = []
                for ctx in joined.split(lengths, dim=1):
                    unpacked = dm._unpack_context(ctx)
                    fused = dm.txtfusion(unpacked, transformer_options=inputs["transformer_options"])
                    txt.append(dm.txtmlp(fused))
                return {**inputs, "txt": torch.cat(txt, dim=1)}

            def restrict(q, k, v, pe, attn_mask, extra_options):
                gated = extra_options["block_index"] < gated_blocks
                key = (h, w, q.device, q.dtype)
                if key not in cache:
                    cache.clear()  # release first-pass biases on hires
                    cache[key] = {}
                biases = cache[key]
                if gated not in biases:
                    masks = krea_bias.resize_masks(spatial, h, w).to(q.device)
                    bias = krea_bias.build_bias(lengths, masks, globals_, gated)
                    biases[gated] = krea_bias.pad_aligned(bias, q.dtype, q.device)
                bias = biases[gated]
                if attn_mask is not None:
                    if attn_mask.ndim == 3:
                        attn_mask = attn_mask.unsqueeze(1)
                    if attn_mask.dtype == torch.bool:
                        bias = bias.masked_fill(~attn_mask, -torch.inf)
                    else:
                        bias = bias + attn_mask
                return {"attn_mask": bias}

            patches = options.get("patches", {}).copy()
            patches["post_input"] = [join_text, *patches.get("post_input", ())]
            patches["attn1_patch"] = [*patches.get("attn1_patch", ()), restrict]
            # SDPA supports additive masks even when the configured kernel does not.
            options = {**options, "patches": patches,
                       "optimized_attention_override": lambda orig, *a, **kw: attention_pytorch(*a, **kw)}
            return executor(x, timesteps, joined, None, None, options, **kwargs)

        def wrapper(executor, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs):
            nonlocal warned_ref
            kinds = transformer_options.get("cond_or_uncond") or []
            hires = tuple(x.shape[-2:]) != tuple(latent_size)
            has_refs = ref_latents is not None and len(ref_latents) > 0
            if has_refs and not warned_ref:
                logger.warning("Krea 2 edit/reference is unsupported, generating without regions")
                warned_ref = True
            if has_refs or context is None or 0 not in kinds or (disable_hr and hires):
                return executor(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

            if all(kind == 0 for kind in kinds):
                return regional(executor, x, timesteps, context, transformer_options, kwargs)

            # CFG can interleave positive and negative chunks of different text lengths.
            outputs = []
            for i, kind in enumerate(kinds):
                def chunk(t):
                    if torch.is_tensor(t) and t.ndim and t.shape[0] == x.shape[0]:
                        return t.chunk(len(kinds))[i]
                    return t

                options = {**transformer_options, "cond_or_uncond": [kind]}
                args = (chunk(x), chunk(timesteps), chunk(context))
                if kind == 0:
                    outputs.append(regional(executor, *args, options, kwargs))
                else:
                    outputs.append(executor(*args, chunk(attention_mask), ref_latents, options, **kwargs))
            return torch.cat(outputs, dim=0)

        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "forge_couple", wrapper)
        patched.model_options.setdefault("transformer_options", {})["eager_reason"] = "Forge Couple"
        return patched
