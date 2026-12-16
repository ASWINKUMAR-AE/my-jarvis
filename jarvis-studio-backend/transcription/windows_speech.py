"""Windows built-in speech recognition fallback when GROQ_API_KEY is absent.

Used only from main.wake_word_loop when Groq Whisper cannot run because no Groq
API key is configured, preserving whisper_transcriber's Groq-only contract and
existing tests. Audio is written only to a short-lived temp WAV during the call
and deleted immediately in TemporaryDirectory cleanup.
"""

from __future__ import annotations

import asyncio
import functools
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyaudio

from transcription import whisper_transcriber as _wt
from wake_word.capture import SAMPLE_RATE, command_after_wake, is_noise

_PRE_ROLL_POST_SAMPLES = int(3.3 * SAMPLE_RATE)
_MIN_POST_CHECK_SAMPLES = int(3.8 * SAMPLE_RATE)
_WARMUP_CHUNKS = 2          # skip USB/driver mic-open DC transient (~160 ms)
_AMBIENT_FLOOR_CAP = 850.0  # handle USB mics whose quiet room hum sits ~350-550 RMS
_LEADING_WAKE_NOISE = re.compile(
    r"^(?:(?:hey|hi|hay|ok(?:ay)?|hello|yo|a)[\s,.!-]*)?"
    r"(?:j|ch|tr|d)[aeou]?r?v[aeiu]s['s]*\b[\s,.:;!?-]*",
    re.IGNORECASE,
)

_PS_RECOGNIZE_SCRIPT = r"""
param([string]$WavPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$recogs = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
if (-not $recogs -or $recogs.Count -eq 0) { exit 2 }
$picked = $recogs | Where-Object { $_.Culture.Name -eq 'en-US' } | Select-Object -First 1
if (-not $picked) { $picked = $recogs | Where-Object { $_.Culture.Name -like 'en-*' } | Select-Object -First 1 }
if (-not $picked) { $picked = $recogs | Select-Object -First 1 }
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine($picked)
try {
    $engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
    $engine.SetInputToWaveFile($WavPath)
    $chunks = New-Object System.Collections.Generic.List[string]
    while ($true) {
        $res = $engine.Recognize()
        if ($null -eq $res) { break }
        if ($res.Text) { [void]$chunks.Add($res.Text.Trim()) }
    }
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    Write-Output ($chunks -join ' ')
} finally {
    $engine.Dispose()
}
""".strip()


@functools.lru_cache(maxsize=1)
def is_available() -> bool:
    """True when running on Windows with at least one System.Speech recognizer."""
    if sys.platform != "win32":
        return False
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Add-Type -AssemblyName System.Speech; "
                "if ([System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers().Count -gt 0) { 'OK' }",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.returncode == 0 and "OK" in (proc.stdout or "")
    except Exception:  # noqa: BLE001
        return False


def _calibrate_adaptive_threshold(calib_rms: list[float]) -> tuple[float, float]:
    """Calibrate ambient floor allowing higher-gain USB mics (~350-850 RMS)."""
    ambient = [r for r in calib_rms if r <= _AMBIENT_FLOOR_CAP]
    if ambient:
        noise_floor = float(np.percentile(ambient, 25))
    else:
        noise_floor = float(_wt.SILENCE_THRESHOLD) / _wt.NOISE_MARGIN
    threshold = max(float(_wt.SILENCE_THRESHOLD), noise_floor * _wt.NOISE_MARGIN)
    return noise_floor, min(threshold, float(_wt.SILENCE_CEILING))


def _record_until_silence() -> np.ndarray:
    """Record from default mic using adaptive noise-floor calibration and HUD controls."""
    pa = pyaudio.PyAudio()
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=_wt.CHUNK_SIZE,
        )
    except Exception:
        pa.terminate()
        raise

    frames: list[np.ndarray] = []
    silent_chunks = 0
    speech_detected = False
    chunks_per_sec = SAMPLE_RATE / _wt.CHUNK_SIZE
    silence_limit = int(_wt.SILENCE_DURATION * chunks_per_sec)
    pre_speech_limit = int(_wt.PRE_SPEECH_TIMEOUT * chunks_per_sec)
    max_chunks = int(_wt.MAX_RECORD_SECS * chunks_per_sec)
    calib_chunks = _WARMUP_CHUNKS + max(3, int(_wt.NOISE_CALIBRATION_SECS * chunks_per_sec))

    threshold = float(_wt.SILENCE_THRESHOLD)
    noise_floor = 0.0
    calib_rms: list[float] = []
    max_rms = 0.0
    cancelled = False

    _wt._cancel_listen.clear()
    _wt._finish_listen.clear()
    ptt = _wt._ptt_mode.is_set()
    try:
        for i in range(max_chunks):
            if _wt._cancel_listen.is_set():
                cancelled = True
                frames = []
                break
            if _wt._finish_listen.is_set():
                break
            data = stream.read(_wt.CHUNK_SIZE, exception_on_overflow=False)
            chunk = np.frombuffer(data, dtype=np.int16)
            frames.append(chunk)

            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            if i >= _WARMUP_CHUNKS:
                max_rms = max(max_rms, rms)

            if i < calib_chunks:
                if i >= _WARMUP_CHUNKS:
                    calib_rms.append(rms)
                if i == calib_chunks - 1:
                    noise_floor, threshold = _calibrate_adaptive_threshold(calib_rms)
                continue

            if _wt._frame_is_speech(rms, threshold, noise_floor, speech_detected):
                speech_detected = True
                silent_chunks = 0
            elif ptt:
                pass
            elif speech_detected:
                silent_chunks += 1
                if silent_chunks >= silence_limit:
                    break
            elif i >= pre_speech_limit:
                frames = []
                break
    finally:
        _wt._ptt_mode.clear()
        stream.stop_stream()
        stream.close()
        pa.terminate()

    if cancelled:
        print("[Whisper] Listening cancelled by user.", flush=True)
        return np.array([], dtype=np.int16)
    print(
        f"[Whisper] mic diag — loudest frame RMS={max_rms:.0f}, "
        f"silence threshold={threshold:.0f}, speech_detected={speech_detected}",
        flush=True,
    )
    if not frames:
        return np.array([], dtype=np.int16)
    return np.concatenate(frames).astype(np.int16)


def _recognize_wav_sync(wav_bytes: bytes) -> str:
    """Recognize speech synchronously from 16kHz mono PCM WAV bytes."""
    if not wav_bytes or sys.platform != "win32":
        return ""
    with tempfile.TemporaryDirectory(prefix="jarvis_stt_") as tmpdir:
        wav_path = Path(tmpdir) / "speech.wav"
        script_path = Path(tmpdir) / "recognize.ps1"
        wav_path.write_bytes(wav_bytes)
        script_path.write_text(_PS_RECOGNIZE_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return ""
        return (proc.stdout or "").strip()


async def transcribe_wav(wav_bytes: bytes) -> str:
    """Asynchronously recognize speech from WAV bytes using Windows System.Speech."""
    if not wav_bytes:
        return ""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _recognize_wav_sync, wav_bytes)


async def transcribe_pcm(audio_i16: np.ndarray) -> str:
    """Asynchronously recognize speech from a 16kHz int16 numpy array."""
    if audio_i16 is None or getattr(audio_i16, "size", 0) == 0:
        return ""
    wav_bytes = _wt._to_wav_bytes(np.asarray(audio_i16, dtype=np.int16))
    return await transcribe_wav(wav_bytes)


async def transcribe_mic() -> str:
    """Capture audio via adaptive mic recorder and transcribe via Windows Speech."""
    loop = asyncio.get_running_loop()
    audio = await loop.run_in_executor(None, _record_until_silence)
    secs = audio.size / SAMPLE_RATE
    if secs == 0:
        print("[Whisper] No audio captured (mic returned silence or speech timed out).", flush=True)
        return ""
    print(f"[Whisper] Captured {secs:.1f}s of audio; transcribing via Windows Speech...", flush=True)
    return await transcribe_pcm(audio)


async def transcribe_clip_command(clip: np.ndarray, speech: bool) -> "str | None":
    """Extract the spoken command from a wake-word clip without Groq Whisper.

    Returns "" when nothing usable was spoken, None when only the wake phrase was
    heard (caller opens a follow-up listen turn), or the extracted command text.
    """
    if not speech or clip is None or getattr(clip, "size", 0) == 0:
        return ""
    text = await transcribe_pcm(clip)
    cmd = command_after_wake(text)
    if cmd is not None:
        if not cmd or is_noise(cmd):
            return None
        return cmd

    # OpenWakeWord already confirmed "Hey Jarvis" and CommandCapture confirmed speech
    # after the wake tail; if Windows SAPI dropped/misheard "Hey Jarvis" in the full
    # clip, inspect just the post-wake portion so the command still runs.
    if clip.size > _MIN_POST_CHECK_SAMPLES:
        post_text = await transcribe_pcm(clip[_PRE_ROLL_POST_SAMPLES:])
        cleaned = _LEADING_WAKE_NOISE.sub("", post_text or "").strip(" ,.:;!?-")
        if cleaned and not is_noise(cleaned):
            return cleaned
    return None
