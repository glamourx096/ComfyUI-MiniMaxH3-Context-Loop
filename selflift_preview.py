"""Execution-only tiny previews with the take's own low-pass audio. Uses KJ's same decoder as Preview Override."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import uuid

from .processing_persistence import sync_file


def tiny_models():
    try:
        import folder_paths
        names = [v for v in folder_paths.get_filename_list("vae_approx") if "taeh3" in v.lower()]
    except (ImportError, AttributeError, KeyError):
        names = []
    return sorted(names) or ["taeh3.safetensors"]


def decoder_loader():
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get("ModelPreviewOverrideKJ")
    if cls is None:
        raise ValueError("SelfLift Seed Hunt needs KJNodes' Tiny VAE support (Model Preview Override KJ).")
    module = importlib.import_module(cls.__module__.rsplit(".", 1)[0] + ".tiny_vae")
    return module.load_tiny_vae_decoder


def check_preview(name, audio_vae=None):
    import av  # Fail before spending time on a low pass if the encoder is unavailable.
    import folder_paths
    decoder_loader()
    if not folder_paths.get_full_path("vae_approx", name):
        raise ValueError("Install taeh3.safetensors in models/vae_approx for SelfLift Seed Hunt previews.")
    av.codec.Codec("libx264", "w")
    if audio_vae is not None:
        audio_sample_rate(audio_vae)
        av.codec.Codec("aac", "w")


def audio_sample_rate(audio_vae):
    """Sample rate of a connected audio VAE, or a clear error for a video VAE."""
    rate = int(getattr(audio_vae, "audio_sample_rate", 0) or 0)
    if rate <= 0:
        rate = int(getattr(getattr(audio_vae, "first_stage_model", None), "output_sample_rate", 0) or 0)
    if rate <= 0:
        raise ValueError("SelfLift preview audio needs the MiniMax H3 audio VAE on audio_vae.")
    return rate


def preview_audio(audio_vae, latent, raw_frames, trim_frames):
    """Decode a take's clean low-pass audio into the preview's delivered frame window."""
    import torch
    from .av_timing import conform_waveform_length, sample_boundary_from_frames
    rate = audio_sample_rate(audio_vae)
    # Core's VAEDecodeAudio contract: [B, samples, channels], then its level trim.
    wave = audio_vae.decode(latent.float()).movedim(-1, 1)[:1].float().detach().cpu()
    std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    wave = (wave / std)[0].clamp_(-1.0, 1.0)
    # H3 audio latents sit on a 40 Hz grid, so they miss the exact frame duration
    # by a fraction of a percent; conform instead of shifting or silencing the seam.
    wave = conform_waveform_length(wave, sample_boundary_from_frames(raw_frames, rate), "SelfLift preview audio")
    return wave[:, sample_boundary_from_frames(trim_frames, rate):], rate


def mux_audio(container, stream, wave, rate):
    """Encode the preview's AAC track in whole encoder frames, locked to the video."""
    import av
    import numpy
    from fractions import Fraction
    pcm = numpy.ascontiguousarray(wave.numpy(), dtype=numpy.float32)
    for start in range(0, pcm.shape[1], 1024):
        frame = av.AudioFrame.from_ndarray(pcm[:, start:start + 1024], format="fltp", layout="stereo")
        frame.sample_rate = int(rate)
        frame.pts = start
        frame.time_base = Fraction(1, int(rate))
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def preview_frames(decoder, video, raw_frames):
    """Stream RGB frames at H3's (1,4,4,4,4) token timing, never a full GPU clip."""
    import torch
    from comfy.model_management import throw_exception_if_processing_interrupted
    if int(video.shape[0]) != 1 or int(video.shape[1]) != 24 or decoder.latent_channels != 24:
        raise ValueError("SelfLift Seed Hunt expects one H3 video and a 24-channel tiny decoder.")
    if getattr(decoder, "decodes_prefix", False):
        decoded = decoder.decode_video(video)
        if len(decoded) < raw_frames:
            raise ValueError("Tiny decoder returned fewer frames than the scene.")
        for frame in decoded[:raw_frames]:
            throw_exception_if_processing_interrupted()
            if frame.dtype != torch.uint8:
                frame = frame.clamp(0, 1).mul(255).to(torch.uint8)
            yield frame.permute(1, 2, 0).contiguous().cpu().numpy()
        return
    emitted = 0
    for index in range(video.shape[2]):
        throw_exception_if_processing_interrupted()
        frame = decoder.decode(video[:, :, index])[0]
        pixels = frame.clamp(0, 1).mul(255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        del frame
        for _ in range((1, 4, 4, 4, 4)[index % 5]):
            if emitted >= raw_frames:
                return
            yield pixels
            emitted += 1
    if emitted != raw_frames:
        raise ValueError("SelfLift tiny preview frame count does not match the scene.")


def save_preview(video, path, tiny_vae, raw_frames, trim_frames=0, audio=None, audio_vae=None):
    import av
    import torch
    from .selflift_hunt_store import _sync_directory
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + "." + uuid.uuid4().hex + ".tmp.mp4")
    decoder = decoder_loader()(tiny_vae)
    if decoder is None:
        raise ValueError("Could not load the H3 tiny VAE; the low pass is saved and can be retried.")
    try:
        with torch.inference_mode(), av.open(str(temporary), "w", format="mp4") as container:
            sound = preview_audio(audio_vae, audio, raw_frames, trim_frames) if audio_vae is not None and audio is not None else None
            stream = None
            audio_stream = None
            for index, pixels in enumerate(preview_frames(decoder, video, int(raw_frames))):
                if index < int(trim_frames):
                    continue
                if stream is None:
                    stream = container.add_stream("libx264", rate=24)
                    stream.width, stream.height = pixels.shape[1], pixels.shape[0]
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf": "20", "preset": "veryfast"}
                    if sound is not None:  # Before the first mux writes the header.
                        audio_stream = container.add_stream("aac", rate=sound[1])
                        audio_stream.layout = "stereo"
                        audio_stream.bit_rate = 128000
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            if stream is None:
                raise ValueError("SelfLift preview is empty after context trim.")
            for packet in stream.encode():
                container.mux(packet)
            if audio_stream is not None:
                mux_audio(container, audio_stream, *sound)
        sync_file(temporary)
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        del decoder
        temporary.unlink(missing_ok=True)
