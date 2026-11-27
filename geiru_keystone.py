"""A clean anchor frame for every continuation.

Adapted from roycho87's GPL-3.0 Geiru Context Suite (Geiru Keystone). Every
later scene's latent 0 is filled with latent 0 of the scene that starts the
shot - a frame sampled before any of the chain's drift existed - and locked, so
the model is told that clean frame sits right before the new picture. After
sampling the chain's own row is put back, so a saved checkpoint and the
delivered video still continue seamlessly from the real predecessor.

This stays out of the sampler's way: the graft is one latent row plus its mask,
and the put-back is one OUTER_SAMPLE wrapper. Nothing here reads samplers,
patches blocks, or inspects attention.
"""

import logging

import torch

WHO = "Geiru Keystone"
ROW = 0
LATENT_KEY = "geiru_keystone_original"
WRAPPER_KEY = "geiru_keystone_restore"


def graft(video, mask, anchor):
    """Write the anchor's first latent into `video`'s latent 0 and lock it.

    `video`/`mask` are the target scene's [B,C,T,H,W] tensors, mutated in
    place. Returns the row that was there before, for the post-sampling restore.
    """
    if not torch.is_tensor(anchor) or anchor.ndim != 5:
        raise ValueError(
            f"{WHO}: the anchor must be an [B,C,T,H,W] video latent, got "
            f"{tuple(getattr(anchor, 'shape', ()))}.")
    if (int(anchor.shape[1]) != int(video.shape[1])
            or tuple(anchor.shape[3:]) != tuple(video.shape[3:])):
        raise ValueError(
            f"{WHO}: anchor latent {tuple(anchor.shape)} doesn't match this "
            f"scene {tuple(video.shape)} (same model and resolution needed).")
    original = video[:, :, ROW:ROW + 1].clone()
    video[:, :, ROW:ROW + 1] = anchor[:, :, :1].to(
        device=video.device, dtype=video.dtype)
    if tuple(mask.shape) == tuple(video.shape):
        mask[:, :, ROW:ROW + 1] = 0.0
    return original


def install(model, original):
    """Clone `model` and put the chain's own latent 0 back after sampling."""
    from comfy.patcher_extension import WrappersMP

    patched = model.clone()
    patched.add_wrapper_with_key(
        WrappersMP.OUTER_SAMPLE,
        WRAPPER_KEY,
        _restore(original),
    )
    return patched


def _restore(original):
    import comfy.utils

    def wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            shapes = kwargs.get("latent_shapes")
            parts = ([part.clone() for part in comfy.utils.unpack_latents(out, shapes)]
                     if shapes else [out.clone()])
            video = parts[0]
            if video.ndim != 5 or int(video.shape[2]) <= ROW:
                logging.warning(
                    "[%s] sampler output is not an H3 video latent - the "
                    "anchor row was left in place", WHO)
                return out
            video[:, :, ROW:ROW + 1] = original.to(
                device=video.device, dtype=video.dtype)
            parts[0] = video
            return comfy.utils.pack_latents(parts)[0] if shapes else video
        except Exception as exc:  # never lose a finished render over this
            logging.warning(
                "[%s] couldn't put the chain's own latent back (%s); output "
                "left as sampled", WHO, exc)
            return out
    return wrapper
