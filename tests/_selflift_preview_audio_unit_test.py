"""SelfLift review preview audio: decode/window contract and a real AAC mux.

Real temporary MP4 files, CPU tensors and synthetic frames only; the audio VAE
is a double so no weights, GPU or project are involved.
"""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import av
import numpy as np

import _selflift_hunt_unit_test as h


FPS = 24
RATE = 32000


class AudioVAE:
    """Decode double returning core's [B, samples, channels] audio contract."""

    audio_sample_rate = RATE

    def __init__(self):
        self.shapes = []

    def decode(self, latent):
        self.shapes.append(tuple(latent.shape))
        samples = int(latent.shape[-1]) * 800
        wave = h.torch.empty(1, samples, 2)
        wave[..., 0] = -1.0
        wave[:, samples // 2:, 0] = 1.0
        wave[..., 1] = 0.5
        return wave


class PreviewAudioTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="h3-selflift-audio-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.vae = AudioVAE()

    def test_trimmed_window_matches_the_delivered_frame_count(self):
        latent = h.torch.zeros(1, 32, 2, 5)
        wave, rate = h.preview.preview_audio(self.vae, latent, raw_frames=3, trim_frames=0)
        self.assertEqual(rate, RATE)
        self.assertEqual(self.vae.shapes, [(1, 32, 2, 5)])
        self.assertEqual(tuple(wave.shape), (2, round(3 / FPS * RATE)))
        self.assertLess(float(wave[0, 0]), 0.0)
        self.assertGreater(float(wave[0, -1]), 0.0)
        # H3 audio latents sit on a 40 Hz grid: the decoder returned 4000 samples
        # here, but a 56-frame scene returns fewer than the frame timeline and is
        # time-conformed rather than padded or shifted.
        short, _ = h.preview.preview_audio(self.vae, h.torch.zeros(1, 32, 2, 93), raw_frames=56, trim_frames=0)
        self.assertEqual(tuple(short.shape), (2, round(56 / FPS * RATE)))
        trimmed, _ = h.preview.preview_audio(self.vae, latent, raw_frames=3, trim_frames=1)
        # Two rounded boundaries can land one sample either side of the exact window.
        self.assertLessEqual(abs(trimmed.shape[1] - round(2 / FPS * RATE)), 1)
        self.assertLess(float(trimmed[0, 0]), 0.0)

    def test_audio_sample_rate_rejects_a_video_vae(self):
        with self.assertRaisesRegex(ValueError, "H3 audio VAE"):
            h.preview.audio_sample_rate(object())
        first_stage = type("Decoder", (), {"output_sample_rate": 48000})()
        wrapper = type("VAE", (), {"audio_sample_rate": 0, "first_stage_model": first_stage})()
        self.assertEqual(h.preview.audio_sample_rate(wrapper), 48000)

    def test_save_preview_muxes_the_takes_audio(self):
        frames = [np.full((32, 32, 3), value, dtype=np.uint8) for value in (0, 64, 128)]
        path = self.root / "take_0001.mp4"
        with patch.object(h.preview, "decoder_loader", return_value=lambda name: object()), \
                patch.object(h.preview, "preview_frames", return_value=iter(frames)):
            h.preview.save_preview(None, path, "synthetic", raw_frames=3, trim_frames=0,
                                   audio=h.torch.zeros(1, 32, 2, 5), audio_vae=self.vae)
        with av.open(str(path)) as container:
            streams = {stream.type: stream for stream in container.streams}
            self.assertEqual(sorted(streams), ["audio", "video"])
            self.assertEqual(int(streams["audio"].rate), RATE)
            self.assertEqual(float(container.duration) / av.time_base, 3 / FPS)
        # Without audio_vae the same preview stays a silent video file.
        silent = self.root / "take_0002.mp4"
        with patch.object(h.preview, "decoder_loader", return_value=lambda name: object()), \
                patch.object(h.preview, "preview_frames", return_value=iter(frames)):
            h.preview.save_preview(None, silent, "synthetic", raw_frames=3, trim_frames=0,
                                   audio=h.torch.zeros(1, 32, 2, 5))
        with av.open(str(silent)) as container:
            self.assertEqual([stream.type for stream in container.streams], ["video"])


if __name__ == "__main__":
    unittest.main()
