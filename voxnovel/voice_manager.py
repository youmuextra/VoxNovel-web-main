from dataclasses import dataclass
from typing import Optional

from .config import AppConfig, EmotionParams, VoiceProfile


@dataclass
class VoiceAssignment:
    """Resolved voice + emotion parameters for a single segment."""
    voice_profile: VoiceProfile
    emotion_params: EmotionParams
    speaker_id: str
    effective_pitch: float
    effective_speed: float
    effective_volume: float
    tts_prompt_prefix: str
    tts_instruct: str = ""


class VoiceManager:
    """
    Manages character-to-voice mapping and emotion-to-parameter lookups.

    Characters are matched to the best-fit VoiceProfile based on:
    1. Explicit user mapping (highest priority)
    2. Heuristic matching from character name/description
    3. Default fallback
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self._profiles: dict[str, VoiceProfile] = {
            p.name: p for p in self.config.voice_profiles
        }
        self._emotions: dict[str, EmotionParams] = {
            e.emotion: e for e in self.config.emotion_params
        }
        self._character_map: dict[str, str] = {}  # character_name -> profile_name

    def assign_character(self, character: str, profile_name: str) -> None:
        """Explicitly assign a voice profile to a character."""
        if profile_name not in self._profiles:
            available = list(self._profiles.keys())
            raise ValueError(f"Unknown profile '{profile_name}'. Available: {available}")
        self._character_map[character] = profile_name

    def auto_assign_characters(self, characters: list[str]) -> dict[str, str]:
        """Auto-assign voice profiles to a list of characters."""
        available_profiles = list(self._profiles.keys())
        assigned = dict(self._character_map)

        for i, char in enumerate(characters):
            if char in assigned:
                continue
            if char == "旁白":
                assigned[char] = "narrator_male"
            else:
                # Round-robin through non-narrator profiles
                non_narrator = [p for p in available_profiles
                                if not p.startswith("narrator")]
                idx = (i - (1 if "旁白" in characters else 0)) % max(len(non_narrator), 1)
                assigned[char] = non_narrator[idx]

        self._character_map.update(assigned)
        return assigned

    def resolve(self, character: str, emotion: str) -> VoiceAssignment:
        """Resolve voice + emotion parameters for a character-emotion pair."""
        profile_name = self._character_map.get(character)
        if profile_name is None:
            # Auto-assign on the fly
            self.auto_assign_characters([character])
            profile_name = self._character_map[character]

        profile = self._profiles[profile_name]
        emotion_params = self._emotions.get(emotion, self._emotions["neutral"])

        return VoiceAssignment(
            voice_profile=profile,
            emotion_params=emotion_params,
            speaker_id=profile.speaker_id,
            effective_pitch=profile.base_pitch + emotion_params.pitch_shift,
            effective_speed=profile.base_speed + emotion_params.speed_shift,
            effective_volume=profile.base_volume + emotion_params.volume_shift,
            tts_prompt_prefix=emotion_params.prompt_modifier,
            tts_instruct=emotion_params.instruct,
        )

    def get_profile(self, profile_name: str) -> Optional[VoiceProfile]:
        return self._profiles.get(profile_name)

    def get_emotion(self, emotion: str) -> Optional[EmotionParams]:
        return self._emotions.get(emotion, self._emotions.get("neutral"))

    @property
    def available_profiles(self) -> list[str]:
        return list(self._profiles.keys())

    @property
    def available_emotions(self) -> list[str]:
        return list(self._emotions.keys())
