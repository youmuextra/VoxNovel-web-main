"""Synthesis service — orchestrates the VoxNovel pipeline with DB persistence."""
import json
import logging
import os
from pathlib import Path

from sqlalchemy.orm import Session

from ..config import web_config
from ..database import SessionLocal
from .project_service import (
    add_segment,
    ensure_media_dir,
    get_project,
    get_project_media_dir,
    set_project_analyzed,
    set_project_completed,
    update_project_status,
    update_progress,
)

logger = logging.getLogger(__name__)


def process_project(project_id: int):
    """Process a pending project through the full VoxNovel pipeline.

    Called by the background worker thread. Uses its own DB session.
    """
    db = SessionLocal()
    try:
        project = get_project(db, project_id)
        if not project:
            logger.error("Project %d not found", project_id)
            return
        if project.status != "pending":
            logger.warning("Project %d is not pending (status=%s), skipping", project_id, project.status)
            return

        text = project.original_text

        # ── Phase 1: Text Analysis ──
        update_project_status(db, project_id, "analyzing")
        logger.info("Project %d: analyzing text (%d chars)...", project_id, len(text))

        from voxnovel.config import AppConfig
        from voxnovel.text_analyzer import TextAnalyzer

        app_config = web_config.app
        analyzer = TextAnalyzer(app_config.deepseek)
        script = analyzer.analyze(text)

        # Determine title
        title = script.title or project.title
        if title == "Untitled" and script.title:
            project.title = script.title

        # ── Phase 2: Voice Assignment ──
        from voxnovel.voice_manager import VoiceManager

        voice_manager = VoiceManager(app_config)

        # Apply custom voice mapping from project if present
        if project.voice_mapping_json:
            try:
                custom_map = json.loads(project.voice_mapping_json)
                for char, profile in custom_map.items():
                    voice_manager.assign_character(char, profile)
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Invalid voice mapping JSON: %s", e)

        voice_manager.auto_assign_characters(script.characters)

        voice_mapping = dict(voice_manager._character_map)

        # Save analysis results
        analysis_json = json.dumps(script.raw_json, ensure_ascii=False)
        voice_mapping_json = json.dumps(voice_mapping, ensure_ascii=False)
        set_project_analyzed(
            db, project_id,
            analysis_json=analysis_json,
            voice_mapping_json=voice_mapping_json,
            character_count=len(script.characters),
            segment_count=len(script.segments),
        )

        # ── Phase 3: Synthesize Segments ──
        from voxnovel.tts_engine import create_tts_engine

        tts = create_tts_engine(
            backend=app_config.qwen_tts.backend,
            config=app_config.qwen_tts,
            voice_profiles=app_config.voice_profiles,
        )

        media_dir = ensure_media_dir(project_id)
        results: list[dict] = []
        sample_rate = app_config.qwen_tts.sample_rate

        for i, seg in enumerate(script.segments):
            voice = voice_manager.resolve(seg.character, seg.emotion)
            seg_path = str(media_dir / f"seg_{i:04d}.wav")

            try:
                audio_path = tts.synthesize(seg.text, voice, seg_path)
                from voxnovel.audio_utils import get_wav_duration
                duration_ms = get_wav_duration(audio_path)

                add_segment(
                    db, project_id, i,
                    segment_type=seg.segment_type,
                    character=seg.character,
                    text=seg.text,
                    emotion=seg.emotion,
                    subtext=seg.subtext,
                    scene_id=seg.scene_id,
                    voice_profile=voice.voice_profile.name,
                    speaker_id=voice.speaker_id,
                    audio_path=f"seg_{i:04d}.wav",
                    duration_ms=duration_ms,
                    success=True,
                )
                results.append({
                    "index": i,
                    "audio_path": audio_path,
                    "scene_id": seg.scene_id,
                    "speaker_id": voice.speaker_id,
                    "success": True,
                })
                logger.debug("Segment %d/%d OK (%.0f ms)", i + 1, len(script.segments), duration_ms)
            except Exception as e:
                logger.error("Segment %d failed: %s", i, e)
                # Generate silence for failed segment
                from voxnovel.audio_utils import make_silence, save_wav
                silence = make_silence(500, sample_rate)
                save_wav(seg_path, silence, sample_rate)

                add_segment(
                    db, project_id, i,
                    segment_type=seg.segment_type,
                    character=seg.character,
                    text=seg.text,
                    emotion=seg.emotion,
                    subtext=seg.subtext,
                    scene_id=seg.scene_id,
                    voice_profile=voice.voice_profile.name,
                    speaker_id=voice.speaker_id,
                    audio_path=f"seg_{i:04d}.wav",
                    duration_ms=500.0,
                    success=False,
                    error_message=str(e),
                )
                results.append({
                    "index": i,
                    "audio_path": seg_path,
                    "scene_id": seg.scene_id,
                    "speaker_id": voice.speaker_id,
                    "success": False,
                })

            update_progress(db, project_id, i + 1)

        # ── Phase 4: Concatenate Final Audio ──
        import numpy as np
        from voxnovel.audio_utils import make_silence, read_wav_int16, save_wav

        final_path = str(media_dir / "final.wav")
        parts: list[np.ndarray] = []
        prev_scene = results[0]["scene_id"] if results else 0

        for i, r in enumerate(results):
            if i > 0:
                if r["scene_id"] != prev_scene:
                    pause = make_silence(app_config.scene_pause_ms, sample_rate)
                else:
                    pause = make_silence(app_config.segment_pause_ms, sample_rate)
                parts.append(pause)

            samples, sr, _ = read_wav_int16(r["audio_path"])
            if sr != sample_rate:
                from voxnovel.audio_utils import _resample
                samples = _resample(samples, sr, sample_rate)
            parts.append(samples.flatten())
            prev_scene = r["scene_id"]

        combined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        save_wav(final_path, combined, sample_rate)
        total_duration_ms = (len(combined) / sample_rate) * 1000

        set_project_completed(db, project_id, "final.wav", total_duration_ms)
        logger.info("Project %d: completed (%.1f s, %d segments)",
                     project_id, total_duration_ms / 1000, len(results))

    except Exception as e:
        logger.exception("Project %d: fatal error during processing", project_id)
        try:
            update_project_status(db, project_id, "failed", error_message=str(e))
        except Exception:
            pass
    finally:
        db.close()
