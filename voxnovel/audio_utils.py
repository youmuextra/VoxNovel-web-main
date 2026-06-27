"""Lightweight WAV audio utilities — replaces pydub for Python 3.13+ compatibility."""

import io
import os
import struct
import tempfile
import time
import wave
from typing import Optional, Union

import numpy as np


def wav_bytes_to_array(data: bytes) -> tuple[np.ndarray, int, int]:
    """Parse WAV bytes → (samples, sample_rate, channels). Samples are float32 [-1, 1]."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        sample_width = wf.getsampwidth()

    if sample_width == 2:
        fmt = f"<{n_frames * channels}h"
        samples = np.array(struct.unpack(fmt, raw), dtype=np.float32)
    elif sample_width == 4:
        fmt = f"<{n_frames * channels}i"
        samples = np.array(struct.unpack(fmt, raw), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    samples = samples.astype(np.float32) / 32767.0
    if channels > 1:
        samples = samples.reshape(-1, channels)

    return samples, sample_rate, channels


def wav_bytes_to_int16(data: bytes) -> tuple[np.ndarray, int, int]:
    """Parse WAV bytes → (int16_samples, sample_rate, channels)."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        sample_width = wf.getsampwidth()

    dtype = {2: np.int16, 4: np.int32}.get(sample_width)
    if dtype is None:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    samples = np.frombuffer(raw, dtype=dtype)
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, sample_rate, channels


def array_to_wav_bytes(samples: np.ndarray, sample_rate: int,
                       channels: int = 1, sample_width: int = 2) -> bytes:
    """Convert numpy array to WAV bytes. Accepts float32 [-1,1] or int16."""
    if samples.dtype == np.float32 or samples.dtype == np.float64:
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def save_wav(path: str, samples: np.ndarray, sample_rate: int,
             channels: int = 1) -> str:
    """Save numpy array as a WAV file. Returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = array_to_wav_bytes(samples, sample_rate, channels)
    with open(path, "wb") as f:
        f.write(data)
    return path


def save_bytes_as_wav(path: str, data: bytes) -> str:
    """Save raw WAV bytes to a file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def read_wav(path: str) -> tuple[np.ndarray, int, int]:
    """Read WAV file → (float32_samples, sample_rate, channels)."""
    with open(path, "rb") as f:
        return wav_bytes_to_array(f.read())


def read_wav_int16(path: str) -> tuple[np.ndarray, int, int]:
    """Read WAV file → (int16_samples, sample_rate, channels)."""
    with open(path, "rb") as f:
        return wav_bytes_to_int16(f.read())


def get_wav_duration(path: str) -> float:
    """Get duration of a WAV file in milliseconds."""
    with wave.open(path, "rb") as wf:
        return (wf.getnframes() / wf.getframerate()) * 1000


def make_silence(duration_ms: int, sample_rate: int = 24000) -> np.ndarray:
    """Generate silent int16 samples for given duration."""
    n_samples = int(duration_ms / 1000 * sample_rate)
    return np.zeros(n_samples, dtype=np.int16)


def concat_wav_files(file_paths: list[str], pause_ms: int = 0,
                     sample_rate: int = 24000) -> np.ndarray:
    """Concatenate multiple WAV files with optional pauses. Returns int16 array."""
    parts: list[np.ndarray] = []
    silence = make_silence(pause_ms, sample_rate) if pause_ms > 0 else None

    for i, path in enumerate(file_paths):
        samples, sr, _ = read_wav_int16(path)
        if sr != sample_rate:
            samples = _resample(samples, sr, sample_rate)
        parts.append(samples.flatten())
        if silence is not None and i < len(file_paths) - 1:
            parts.append(silence)

    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


def _resample(samples: np.ndarray, orig_rate: int, target_rate: int) -> np.ndarray:
    """Simple linear resampling."""
    if orig_rate == target_rate:
        return samples
    duration = len(samples) / orig_rate
    new_len = int(duration * target_rate)
    indices = np.linspace(0, len(samples) - 1, new_len)
    return np.interp(indices, np.arange(len(samples)), samples).astype(samples.dtype)


def temp_wav_path() -> str:
    return os.path.join(tempfile.gettempdir(), f"voxnovel_{time.time_ns()}.wav")
