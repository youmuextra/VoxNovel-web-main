import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DeepSeekConfig:
    """Configuration for DeepSeek model (text analysis)."""
    api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
    model: str = "deepseek-v4-flash"
    temperature: float = 0.3
    max_tokens: int = 4096


@dataclass
class QwenTTSConfig:
    """Configuration for Qwen3-TTS model (voice synthesis)."""
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    tokenizer_model: str = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
    local_model_path: str = field(default_factory=lambda: os.getenv(
        "QWEN_TTS_LOCAL_PATH", "./models/Qwen3-TTS-12Hz-0.6B-CustomVoice"))
    device: str = field(default_factory=lambda: os.getenv("QWEN_TTS_DEVICE", "cuda:0"))
    base_url: Optional[str] = None  # Set if using custom HTTP endpoint
    sample_rate: int = 24000
    backend: str = "local"  # "local", "dashscope", or "mock"


@dataclass
class VoiceProfile:
    """A voice profile defining timbre and speech characteristics."""
    name: str
    speaker_id: str
    description: str
    base_pitch: float = 1.0      # Pitch multiplier (0.5-2.0)
    base_speed: float = 1.0      # Speed multiplier (0.5-2.0)
    base_volume: float = 0.0     # Volume adjustment in dB
    ref_audio: Optional[str] = None  # Path to reference audio for voice cloning
    ref_text: Optional[str] = None   # Transcript of reference audio
    customvoice_speaker: str = ""  # Built-in speaker name for CustomVoice model


@dataclass
class EmotionParams:
    """Speech parameter adjustments per emotion."""
    emotion: str
    pitch_shift: float = 0.0     # Relative pitch change
    speed_shift: float = 0.0     # Relative speed change
    volume_shift: float = 0.0    # Relative volume change (dB)
    prompt_modifier: str = ""    # Text prefix for DashScope API
    instruct: str = ""           # Instruction for local TTS model (instruct param)


@dataclass
class AppConfig:
    """Master configuration."""
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    qwen_tts: QwenTTSConfig = field(default_factory=QwenTTSConfig)
    output_dir: str = "./output"
    temp_dir: str = "./temp"

    # Voice profiles for different character archetypes
    # customvoice_speaker maps to Qwen3-TTS CustomVoice built-in speakers:
    #   Vivian (bright young female, CN), Serena (warm gentle female, CN),
    #   Uncle_Fu (seasoned male, CN), Dylan (youthful Beijing male, CN),
    #   Eric (lively Sichuan male, CN), Ryan (dynamic male, EN),
    #   Aiden (sunny American male, EN), Ono_Anna (playful female, JP),
    #   Sohee (warm female, KR)
    voice_profiles: list = field(default_factory=lambda: [
        VoiceProfile("elder_male", "voice_001", "老年男性，深沉稳重",
                     base_pitch=0.85, base_speed=0.9, customvoice_speaker="Uncle_Fu"),
        VoiceProfile("middle_male", "voice_002", "中年男性，成熟有力",
                     base_pitch=1.0, base_speed=1.0, customvoice_speaker="Dylan"),
        VoiceProfile("young_male", "voice_003", "青年男性，朝气明亮",
                     base_pitch=1.1, base_speed=1.05, customvoice_speaker="Eric"),
        VoiceProfile("elder_female", "voice_004", "老年女性，慈祥和蔼",
                     base_pitch=1.15, base_speed=0.9, customvoice_speaker="Ono_Anna"),
        VoiceProfile("middle_female", "voice_005", "中年女性，温婉知性",
                     base_pitch=1.3, base_speed=1.0, customvoice_speaker="Serena"),
        VoiceProfile("young_female", "voice_006", "少女，清脆活泼",
                     base_pitch=1.45, base_speed=1.1, customvoice_speaker="Vivian"),
        VoiceProfile("child", "voice_007", "儿童，天真可爱",
                     base_pitch=1.6, base_speed=1.15, customvoice_speaker="Vivian"),
        VoiceProfile("narrator_male", "voice_008", "男声旁白，平稳清晰",
                     base_pitch=1.0, base_speed=0.95, customvoice_speaker="Aiden"),
        VoiceProfile("narrator_female", "voice_009", "女声旁白，温柔清晰",
                     base_pitch=1.3, base_speed=0.95, customvoice_speaker="Sohee"),
        VoiceProfile("villain", "voice_010", "反派角色，阴沉冷峻",
                     base_pitch=0.75, base_speed=0.85, customvoice_speaker="Ryan"),
        VoiceProfile("robust_male", "voice_011", "粗犷男声，豪迈洪亮",
                     base_pitch=0.9, base_speed=1.0, base_volume=2.0, customvoice_speaker="Uncle_Fu"),
    ])

    # Emotion parameters
    emotion_params: list = field(default_factory=lambda: [
        EmotionParams("neutral",  pitch_shift=0.0,  speed_shift=0.0,  volume_shift=0,
                      prompt_modifier="", instruct=""),
        EmotionParams("happy",   pitch_shift=0.08, speed_shift=0.05, volume_shift=1,
                      prompt_modifier="用喜悦开心的语气说：", instruct="用开心愉悦的语气，语调上扬，充满活力"),
        EmotionParams("sad",     pitch_shift=-0.08, speed_shift=-0.1, volume_shift=-2,
                      prompt_modifier="用悲伤低落的语气说：", instruct="用悲伤低落的语气，声音低沉缓慢，情绪低落"),
        EmotionParams("angry",   pitch_shift=0.05, speed_shift=0.1,  volume_shift=3,
                      prompt_modifier="用愤怒激烈的语气说：", instruct="用愤怒激烈的语气，声音提高，语速加快"),
        EmotionParams("fearful", pitch_shift=0.1,  speed_shift=0.15, volume_shift=-1,
                      prompt_modifier="用恐惧颤抖的语气说：", instruct="用恐惧颤抖的语气，声音发颤，断断续续"),
        EmotionParams("surprised", pitch_shift=0.12, speed_shift=0.08, volume_shift=2,
                      prompt_modifier="用惊讶的语气说：", instruct="用惊讶的语气，语调上扬，表示意外"),
        EmotionParams("calm",    pitch_shift=-0.02, speed_shift=-0.05, volume_shift=-1,
                      prompt_modifier="用平静淡然的语气说：", instruct="用平静淡然的语气，语调平稳，从容不迫"),
    ])

    # Silence between segments (ms)
    segment_pause_ms: int = 300
    scene_pause_ms: int = 800

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create config from environment variables, with sensible defaults."""
        return cls()
