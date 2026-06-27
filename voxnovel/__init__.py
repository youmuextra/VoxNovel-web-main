"""
VoxNovel — AIGC-based Multi-Character Audiobook Voice Synthesis System.

Core library package providing text analysis, voice management, TTS engines,
and the main synthesis pipeline.
"""

from .config import AppConfig, DeepSeekConfig, QwenTTSConfig, VoiceProfile, EmotionParams
from .text_analyzer import TextAnalyzer, RuleBasedAnalyzer, DialogueSegment, AnalyzedScript
from .tts_engine import (
    TTSEngine,
    DashScopeTTSEngine,
    LocalTTSEngine,
    MockTTSEngine,
    create_tts_engine,
)
from .voice_manager import VoiceManager, VoiceAssignment
from .pipeline import VoxNovelPipeline, PipelineResult, SynthesisResult

__version__ = "0.1.0"
