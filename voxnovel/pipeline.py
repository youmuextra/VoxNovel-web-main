import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .audio_utils import (
    concat_wav_files,
    make_silence,
    save_wav,
    temp_wav_path,
    get_wav_duration,
)
from .config import AppConfig
from .text_analyzer import AnalyzedScript, DialogueSegment, TextAnalyzer
from .tts_engine import TTSEngine, create_tts_engine
from .voice_manager import VoiceAssignment, VoiceManager

logger = logging.getLogger(__name__)


@dataclass
class SynthesisResult:
    """Result of synthesizing a single segment."""
    segment: DialogueSegment
    voice: VoiceAssignment
    audio_path: str
    duration_ms: float
    success: bool = True
    error: str = ""


@dataclass
class PipelineResult:
    """Result of the full pipeline run."""
    script: AnalyzedScript
    segments: list[SynthesisResult] = field(default_factory=list)
    output_path: str = ""
    total_duration_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


class VoxNovelPipeline:
    """
    Main pipeline: Text → Analysis → Voice Assignment → TTS → Audiobook.

    Usage:
        pipeline = VoxNovelPipeline(config)
        result = pipeline.run("张三说：'你好！' 李四叹了口气...")
        # result.output_path -> path to final WAV file
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self.analyzer = TextAnalyzer(self.config.deepseek)
        self.voice_manager = VoiceManager(self.config)
        self.tts: TTSEngine = create_tts_engine(
            backend=self.config.qwen_tts.backend,
            config=self.config.qwen_tts,
            voice_profiles=self.config.voice_profiles,
        )
        self._sample_rate = self.config.qwen_tts.sample_rate

    def run(self, text: str, output_path: Optional[str] = None) -> PipelineResult:
        """Execute the full pipeline on raw input text."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.temp_dir, exist_ok=True)

        # Phase 1: Text analysis
        script = self.analyzer.analyze(text)

        # Phase 2: Auto-assign voices to characters
        self.voice_manager.auto_assign_characters(script.characters)

        # Phase 3: Synthesize each segment
        results: list[SynthesisResult] = []
        for i, seg in enumerate(script.segments):
            voice = self.voice_manager.resolve(seg.character, seg.emotion)
            temp_path = os.path.join(self.config.temp_dir, f"seg_{i:04d}.wav")

            try:
                audio_path = self.tts.synthesize(seg.text, voice, temp_path)
                duration_ms = get_wav_duration(audio_path)
                results.append(SynthesisResult(
                    segment=seg, voice=voice,
                    audio_path=audio_path, duration_ms=duration_ms,
                ))
            except Exception as e:
                logger.error("segment %d (%s): %s", i, seg.character, e)
                silence_path = os.path.join(self.config.temp_dir, f"err_{i:04d}.wav")
                silence = make_silence(500, self._sample_rate)
                save_wav(silence_path, silence, self._sample_rate)
                results.append(SynthesisResult(
                    segment=seg, voice=voice,
                    audio_path=silence_path, duration_ms=500,
                    success=False, error=str(e),
                ))

        # Phase 4: Concatenate with pauses
        if output_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.config.output_dir, f"audiobook_{timestamp}.wav")

        total_duration = self._concatenate(results, output_path)

        metadata = {
            "title": script.title,
            "characters": script.characters,
            "voice_mapping": dict(self.voice_manager._character_map),
            "segment_count": len(results),
            "failed_segments": sum(1 for r in results if not r.success),
        }

        return PipelineResult(
            script=script,
            segments=results,
            output_path=output_path,
            total_duration_ms=total_duration,
            metadata=metadata,
        )

    def run_from_file(self, filepath: str, output_path: Optional[str] = None) -> PipelineResult:
        """Read input from a text file and run the pipeline."""
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        return self.run(text, output_path)

    def run_script(self, script: AnalyzedScript,
                   output_path: Optional[str] = None) -> PipelineResult:
        """Run TTS synthesis directly from a pre-analyzed script."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.temp_dir, exist_ok=True)

        self.voice_manager.auto_assign_characters(script.characters)

        results: list[SynthesisResult] = []
        for i, seg in enumerate(script.segments):
            voice = self.voice_manager.resolve(seg.character, seg.emotion)
            temp_path = os.path.join(self.config.temp_dir, f"seg_{i:04d}.wav")

            try:
                audio_path = self.tts.synthesize(seg.text, voice, temp_path)
                duration_ms = get_wav_duration(audio_path)
                results.append(SynthesisResult(
                    segment=seg, voice=voice,
                    audio_path=audio_path, duration_ms=duration_ms,
                ))
            except Exception as e:
                logger.error("segment %d (%s): %s", i, seg.character, e)
                silence_path = os.path.join(self.config.temp_dir, f"err_{i:04d}.wav")
                silence = make_silence(500, self._sample_rate)
                save_wav(silence_path, silence, self._sample_rate)
                results.append(SynthesisResult(
                    segment=seg, voice=voice,
                    audio_path=silence_path, duration_ms=500,
                    success=False, error=str(e),
                ))

        if output_path is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.config.output_dir, f"audiobook_{timestamp}.wav")

        total_duration = self._concatenate(results, output_path)

        metadata = {
            "title": script.title,
            "characters": script.characters,
            "voice_mapping": dict(self.voice_manager._character_map),
            "segment_count": len(results),
            "failed_segments": sum(1 for r in results if not r.success),
        }

        return PipelineResult(
            script=script,
            segments=results,
            output_path=output_path,
            total_duration_ms=total_duration,
            metadata=metadata,
        )

    def save_metadata(self, result: PipelineResult, filepath: Optional[str] = None):
        """Save pipeline run metadata as JSON."""
        if filepath is None:
            filepath = result.output_path.replace(".wav", ".json")

        meta = {
            **result.metadata,
            "output_path": result.output_path,
            "total_duration_ms": result.total_duration_ms,
            "total_duration_s": round(result.total_duration_ms / 1000, 1),
            "segments": [
                {
                    "index": r.segment.segment_index,
                    "character": r.segment.character,
                    "text": r.segment.text[:80],
                    "emotion": r.segment.emotion,
                    "voice_profile": r.voice.voice_profile.name,
                    "speaker_id": r.voice.speaker_id,
                    "duration_ms": r.duration_ms,
                    "success": r.success,
                }
                for r in result.segments
            ],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def _concatenate(self, results: list[SynthesisResult], output_path: str) -> float:
        """Concatenate audio segments with appropriate pauses."""
        if not results:
            silence = make_silence(100, self._sample_rate)
            save_wav(output_path, silence, self._sample_rate)
            return 100.0

        sample_rate = self._sample_rate
        parts: list[np.ndarray] = []

        prev_scene = results[0].segment.scene_id

        for i, r in enumerate(results):
            # Determine pause type
            if i > 0:
                if r.segment.scene_id != prev_scene:
                    pause = make_silence(self.config.scene_pause_ms, sample_rate)
                else:
                    pause = make_silence(self.config.segment_pause_ms, sample_rate)
                parts.append(pause)

            # Read segment audio
            from .audio_utils import read_wav_int16
            samples, sr, _ = read_wav_int16(r.audio_path)
            if sr != sample_rate:
                from .audio_utils import _resample
                samples = _resample(samples, sr, sample_rate)
            parts.append(samples.flatten())

            prev_scene = r.segment.scene_id

        combined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        save_wav(output_path, combined, sample_rate)

        return (len(combined) / sample_rate) * 1000
