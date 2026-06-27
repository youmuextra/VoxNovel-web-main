import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .audio_utils import (
    make_silence,
    save_bytes_as_wav,
    save_wav,
    temp_wav_path,
)
from .config import AppConfig, QwenTTSConfig, VoiceProfile
from .voice_manager import VoiceAssignment

logger = logging.getLogger(__name__)


class TTSEngine(ABC):
    """Abstract TTS engine with built-in audio utilities."""

    @abstractmethod
    def synthesize(self, text: str, voice: VoiceAssignment,
                   output_path: Optional[str] = None) -> str:
        """Synthesize speech, return path to audio file."""
        ...

    @abstractmethod
    def available_speakers(self) -> list[str]:
        """Return list of available speaker IDs."""
        ...

    def _save_audio(self, audio_bytes: bytes, output_path: Optional[str] = None) -> str:
        path = output_path or temp_wav_path()
        return save_bytes_as_wav(path, audio_bytes)

    def _save_audio_from_array(self, audio_array, sample_rate: int,
                                output_path: Optional[str] = None) -> str:
        path = output_path or temp_wav_path()
        if np.issubdtype(audio_array.dtype, np.floating):
            audio_array = np.clip(audio_array, -1.0, 1.0)
            audio_array = (audio_array * 32767).astype(np.int16)
        return save_wav(path, audio_array, sample_rate)

    def _make_silence(self, duration_ms: int, output_path: Optional[str] = None) -> str:
        path = output_path or temp_wav_path()
        samples = make_silence(duration_ms, 24000)
        return save_wav(path, samples, 24000)


class DashScopeTTSEngine(TTSEngine):
    """TTS engine using Alibaba DashScope API (Qwen3-TTS model)."""

    def __init__(self, config: Optional[QwenTTSConfig] = None):
        self.config = config or AppConfig().qwen_tts
        self._speakers: list[str] = []

        import dashscope
        dashscope.api_key = self.config.api_key

    def synthesize(self, text: str, voice: VoiceAssignment,
                   output_path: Optional[str] = None) -> str:
        from dashscope.audio.tts import SpeechSynthesizer, ResultCallback

        if not text.strip():
            return self._make_silence(100, output_path)

        prompt_text = voice.tts_prompt_prefix + text if voice.tts_prompt_prefix else text

        callback = ResultCallback()

        result = SpeechSynthesizer.call(
            model=self.config.model,
            text=prompt_text,
            voice=voice.speaker_id,
            speech_rate=int(voice.effective_speed * 100),
            pitch_rate=int(voice.effective_pitch * 100),
            volume=int(50 + voice.effective_volume * 5),
            sample_rate=self.config.sample_rate,
            format="wav",
            callback=callback,
        )

        if result.get_audio_data() is None:
            raise RuntimeError(
                f"TTS synthesis failed: {result.get_response().get('message', 'unknown error')}"
            )

        return self._save_audio(result.get_audio_data(), output_path)

    def available_speakers(self) -> list[str]:
        return self._speakers


class LocalTTSEngine(TTSEngine):
    """
    Local TTS engine using Qwen3-TTS CustomVoice via the qwen-tts library.

    Uses the CustomVoice variant with 9 built-in speakers — no reference audio
    or SoX dependency needed. Maps our voice profiles to CustomVoice speakers
    and modulates speech via emotion-prefixed prompts.

    Requirements:
        pip install qwen-tts soundfile torch
        # GPU with 4GB+ VRAM recommended for 0.6B model
    """

    # Map our speaker_id to CustomVoice built-in speaker name
    DEFAULT_SPEAKER_MAP = {
        "voice_001": "Uncle_Fu",   # elder_male
        "voice_002": "Dylan",      # middle_male
        "voice_003": "Eric",       # young_male
        "voice_004": "Ono_Anna",   # elder_female
        "voice_005": "Serena",     # middle_female
        "voice_006": "Vivian",     # young_female
        "voice_007": "Vivian",     # child
        "voice_008": "Aiden",      # narrator_male
        "voice_009": "Sohee",      # narrator_female
        "voice_010": "Ryan",       # villain
        "voice_011": "Uncle_Fu",   # robust_male
    }

    def __init__(self, config: Optional[QwenTTSConfig] = None,
                 voice_profiles: Optional[list[VoiceProfile]] = None):
        self.config = config or AppConfig().qwen_tts
        self._voice_profiles = voice_profiles or []
        self._model = None
        self._model_loaded = False
        self._supported_speakers: list[str] = []

        # Build speaker map from voice profiles (fallback to DEFAULT)
        self._speaker_map: dict[str, str] = dict(self.DEFAULT_SPEAKER_MAP)
        for vp in self._voice_profiles:
            if vp.customvoice_speaker:
                self._speaker_map[vp.speaker_id] = vp.customvoice_speaker

    def _load_model(self):
        """Lazy-load the Qwen3-TTS CustomVoice model."""
        if self._model_loaded:
            return

        try:
            import torch  # noqa: F401
            from qwen_tts import Qwen3TTSModel
        except ImportError as e:
            raise RuntimeError(
                "Local Qwen3-TTS requires 'qwen-tts' and 'torch'.\n"
                "  pip install qwen-tts soundfile torch\n"
                f"Missing: {e}"
            )

        model_path = self.config.local_model_path
        if not os.path.exists(model_path):
            if not hasattr(self, '_warned_model_path'):
                logger.info("Model not found at '%s'", model_path)
                logger.info("Downloading from HuggingFace Hub...")
                logger.info("(Set HF_ENDPOINT=https://hf-mirror.com if in China)")
                self._warned_model_path = True
            model_path = self.config.model

        try:
            self._model = Qwen3TTSModel.from_pretrained(
                model_path,
                device_map=self.config.device,
                dtype=torch.bfloat16,
            )
            self._model_loaded = True
            self._supported_speakers = self._model.get_supported_speakers()
            logger.info("Model loaded. Built-in speakers: %s", self._supported_speakers)
        except Exception as e:
            # Provide actionable guidance
            raise RuntimeError(
                f"Failed to load Qwen3-TTS model.\n"
                f"Model: {model_path}\n\n"
                f"Download options:\n"
                f"  Option 1 (HF mirror, China):\n"
                f"    set HF_ENDPOINT=https://hf-mirror.com\n"
                f"    python main.py --demo\n\n"
                f"  Option 2 (ModelScope):\n"
                f"    pip install modelscope\n"
                f"    modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
                f" --local_dir {self.config.local_model_path}\n\n"
                f"  Option 3 (use mock for now):\n"
                f"    python main.py --demo --backend mock\n\n"
                f"Original error: {e}"
            )

    def synthesize(self, text: str, voice: VoiceAssignment,
                   output_path: Optional[str] = None) -> str:
        self._load_model()

        if not text.strip():
            return self._make_silence(100, output_path)

        # Resolve CustomVoice speaker name
        speaker = self._speaker_map.get(voice.speaker_id, "Vivian")

        try:
            # Use instruct parameter for emotion guidance (instead of prepending to text)
            kwargs = {}
            if voice.tts_instruct:
                kwargs["instruct"] = voice.tts_instruct

            wavs, sr = self._model.generate_custom_voice(
                text=text,              # Clean text, no prefix
                language="Chinese",
                speaker=speaker,
                **kwargs,
            )

            audio = wavs[0] if isinstance(wavs, list) else wavs
            if hasattr(audio, "cpu"):
                audio = audio.cpu().numpy()

            return self._save_audio_from_array(audio, sr, output_path)

        except Exception as e:
            raise RuntimeError(
                f"Local TTS synthesis failed for speaker '{speaker}': {e}"
            )

    def available_speakers(self) -> list[str]:
        return self._supported_speakers


class MockTTSEngine(TTSEngine):
    """
    Mock TTS engine for development/testing.

    Generates tone-based audio to simulate different voices and emotions.
    Each speaker archetype maps to a distinct base frequency; emotions modulate
    speed and amplitude so the full pipeline is testable without any API access.
    """

    VOICE_FREQ = {
        "voice_001": 120, "voice_002": 150, "voice_003": 180,
        "voice_004": 220, "voice_005": 260, "voice_006": 300,
        "voice_007": 340, "voice_008": 140, "voice_009": 240,
        "voice_010": 100, "voice_011": 130,
    }

    def __init__(self, config: Optional[QwenTTSConfig] = None):
        self.config = config or AppConfig().qwen_tts

    def synthesize(self, text: str, voice: VoiceAssignment,
                   output_path: Optional[str] = None) -> str:
        if not text.strip():
            return self._make_silence(100, output_path)

        sample_rate = self.config.sample_rate
        base_freq = self.VOICE_FREQ.get(voice.speaker_id, 200)
        freq = base_freq * voice.effective_pitch

        char_duration = 0.15 / voice.effective_speed
        total_duration = max(0.3, len(text) * char_duration)
        total_samples = int(total_duration * sample_rate)

        t = np.linspace(0, total_duration, total_samples, endpoint=False)

        audio = (
            np.sin(2 * np.pi * freq * t) * 0.5 +
            np.sin(2 * np.pi * freq * 2 * t) * 0.2 +
            np.sin(2 * np.pi * freq * 3 * t) * 0.1
        )

        volume_mult = 10 ** (voice.effective_volume / 20)
        audio *= volume_mult

        # Envelope to avoid clicks
        attack = int(0.02 * sample_rate)
        release = int(0.05 * sample_rate)
        if attack > 0:
            audio[:attack] *= np.linspace(0, 1, attack)
        if release > 0:
            audio[-release:] *= np.linspace(1, 0, release)

        audio = np.clip(audio, -1.0, 1.0)
        audio = (audio * 32767).astype(np.int16)

        return self._save_audio_from_array(audio, sample_rate, output_path)

    def available_speakers(self) -> list[str]:
        return list(self.VOICE_FREQ.keys())


def create_tts_engine(backend: str = "local",
                      config: Optional[QwenTTSConfig] = None,
                      voice_profiles: Optional[list[VoiceProfile]] = None) -> TTSEngine:
    """Factory: create the appropriate TTS engine by name."""
    engines = {
        "dashscope": DashScopeTTSEngine,
        "local": LocalTTSEngine,
        "mock": MockTTSEngine,
    }
    engine_cls = engines.get(backend)
    if engine_cls is None:
        raise ValueError(f"Unknown TTS backend '{backend}'. Options: {list(engines.keys())}")

    if backend == "local":
        return engine_cls(config, voice_profiles=voice_profiles)
    return engine_cls(config)
