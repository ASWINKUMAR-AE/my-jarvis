"""Tests for keyless Windows built-in Speech Recognition fallback."""

import unittest
from unittest import mock

import numpy as np

from transcription import windows_speech as ws


class WindowsSpeechTests(unittest.IsolatedAsyncioTestCase):
    def test_adaptive_calibration_handles_usb_mic_floor(self):
        noise_floor, threshold = ws._calibrate_adaptive_threshold([420.0, 440.0, 460.0, 430.0])
        self.assertGreaterEqual(noise_floor, 420.0)
        self.assertGreater(threshold, 600.0)
        self.assertLess(threshold, 800.0)

    async def test_transcribe_clip_command_ignores_silent_wake(self):
        self.assertEqual(await ws.transcribe_clip_command(np.ones(1600, dtype=np.int16), False), "")

    async def test_transcribe_clip_command_extracts_after_wake_phrase(self):
        clip = np.ones(16_000 * 5, dtype=np.int16)
        with mock.patch.object(ws, "transcribe_pcm", mock.AsyncMock(return_value="Hey Jarvis, open notepad")):
            self.assertEqual(await ws.transcribe_clip_command(clip, True), "open notepad")

    async def test_transcribe_clip_command_falls_back_to_follow_up_when_wake_only(self):
        clip = np.ones(16_000 * 5, dtype=np.int16)
        with mock.patch.object(ws, "transcribe_pcm", mock.AsyncMock(return_value="Hey Jarvis.")):
            self.assertIsNone(await ws.transcribe_clip_command(clip, True))

    async def test_transcribe_clip_command_uses_post_wake_slice_when_sapi_drops_wake_word(self):
        clip = np.ones(16_000 * 5, dtype=np.int16)
        with mock.patch.object(
            ws,
            "transcribe_pcm",
            mock.AsyncMock(side_effect=["hey drivers open calculator", "open calculator"]),
        ):
            self.assertEqual(await ws.transcribe_clip_command(clip, True), "open calculator")

    async def test_transcribe_mic_uses_windows_fallback_and_handles_empty(self):
        with mock.patch.object(ws, "_record_until_silence", return_value=np.array([], dtype=np.int16)):
            self.assertEqual(await ws.transcribe_mic(), "")

        samples = np.array([500, -500] * 4000, dtype=np.int16)
        with mock.patch.object(ws, "_record_until_silence", return_value=samples), \
             mock.patch.object(ws, "_recognize_wav_sync", return_value="open notepad"):
            self.assertEqual(await ws.transcribe_mic(), "open notepad")


if __name__ == "__main__":
    unittest.main()
