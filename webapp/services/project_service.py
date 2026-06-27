"""Project service — project and segment CRUD operations."""
import json
import os
import shutil
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from ..config import web_config
from ..models.project import Project, Segment


def create_project(db: Session, user_id: int, title: str, text: str) -> Project:
    """Create a new project with status 'pending'."""
    project = Project(
        user_id=user_id,
        title=title or "Untitled",
        original_text=text,
        status="pending",
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


def get_user_projects(db: Session, user_id: int,
                       page: int = 1, per_page: int = 20) -> list[Project]:
    """Get a user's projects, paginated, most recent first."""
    return (db.query(Project)
            .filter(Project.user_id == user_id)
            .order_by(Project.created_at.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all())


def get_all_projects(db: Session, page: int = 1, per_page: int = 50) -> list[Project]:
    """Get all projects (admin), most recent first."""
    return (db.query(Project)
            .order_by(Project.created_at.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all())


def get_project(db: Session, project_id: int) -> Optional[Project]:
    """Get a project by ID."""
    return db.query(Project).filter(Project.id == project_id).first()


def get_segments(db: Session, project_id: int) -> list[Segment]:
    """Get all segments for a project, ordered by segment_index."""
    return (db.query(Segment)
            .filter(Segment.project_id == project_id)
            .order_by(Segment.segment_index)
            .all())


def update_project_status(db: Session, project_id: int, status: str,
                           error_message: Optional[str] = None) -> Optional[Project]:
    """Update a project's processing status."""
    project = get_project(db, project_id)
    if project:
        project.status = status
        if error_message:
            project.error_message = error_message
        db.commit()
        db.refresh(project)
    return project


def set_project_analyzed(db: Session, project_id: int, analysis_json: str,
                          voice_mapping_json: str, character_count: int,
                          segment_count: int) -> Optional[Project]:
    """Save analysis results and transition to synthesizing."""
    project = get_project(db, project_id)
    if project:
        project.status = "synthesizing"
        project.analysis_json = analysis_json
        project.voice_mapping_json = voice_mapping_json
        project.character_count = character_count
        project.segment_count = segment_count
        project.progress_total = segment_count
        project.progress_current = 0
        db.commit()
        db.refresh(project)
    return project


def set_project_completed(db: Session, project_id: int,
                           final_audio_path: str,
                           total_duration_ms: float) -> Optional[Project]:
    """Mark a project as completed with final audio path."""
    project = get_project(db, project_id)
    if project:
        project.status = "completed"
        project.final_audio_path = final_audio_path
        project.total_duration_ms = total_duration_ms
        project.progress_current = project.progress_total
        db.commit()
        db.refresh(project)
    return project


def update_progress(db: Session, project_id: int, current: int):
    """Update the current progress count for a project."""
    project = get_project(db, project_id)
    if project:
        project.progress_current = current
        db.commit()


def add_segment(db: Session, project_id: int, segment_index: int,
                 segment_type: str, character: str, text: str,
                 emotion: str, subtext: str, scene_id: int,
                 voice_profile: str, speaker_id: str,
                 audio_path: str, duration_ms: float,
                 success: bool, error_message: Optional[str] = None) -> Segment:
    """Add a segment row to the database."""
    seg = Segment(
        project_id=project_id,
        segment_index=segment_index,
        segment_type=segment_type,
        character=character,
        text=text,
        emotion=emotion,
        subtext=subtext,
        scene_id=scene_id,
        voice_profile=voice_profile,
        speaker_id=speaker_id,
        audio_path=audio_path,
        duration_ms=duration_ms,
        success=success,
        error_message=error_message,
    )
    db.add(seg)
    db.commit()
    db.refresh(seg)
    return seg


def get_project_media_dir(project_id: int) -> Path:
    """Get the media directory path for a project."""
    return web_config.media_dir / str(project_id)


def ensure_media_dir(project_id: int) -> Path:
    """Ensure the media directory for a project exists."""
    path = get_project_media_dir(project_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def delete_project(db: Session, project_id: int) -> bool:
    """Delete a project and its media files from disk."""
    project = get_project(db, project_id)
    if not project:
        return False

    # Remove media files from disk
    media_dir = get_project_media_dir(project_id)
    if media_dir.exists():
        shutil.rmtree(media_dir)

    db.delete(project)
    db.commit()
    return True


def update_voice_mapping(db: Session, project_id: int,
                          voice_mapping: dict) -> Optional[Project]:
    """Update the voice mapping for a project and reset status to pending."""
    project = get_project(db, project_id)
    if project:
        project.voice_mapping_json = json.dumps(voice_mapping, ensure_ascii=False)
        project.status = "pending"
        project.error_message = None
        # Clear old segments
        db.query(Segment).filter(Segment.project_id == project_id).delete()
        # Remove old media
        media_dir = get_project_media_dir(project_id)
        if media_dir.exists():
            shutil.rmtree(media_dir)
        ensure_media_dir(project_id)
        db.commit()
        db.refresh(project)
    return project
