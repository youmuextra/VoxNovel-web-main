"""Projects API router — CRUD, audio streaming, voice mapping."""
import os
import tempfile

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..config import web_config
from ..database import get_db
from ..dependencies import get_current_user, get_project_owner
from ..models.project import Project
from ..models.user import User
from ..schemas.project import (ProjectCreate, ProjectListItem, ProjectResponse,
                                VoiceMappingUpdate)
from ..services.epub_service import extract_epub
from ..services.project_service import (create_project, delete_project,
                                        get_project, get_segments,
                                        get_user_projects, update_voice_mapping)

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.get("/", response_model=list[ProjectListItem])
def list_projects(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List the current user's projects."""
    projects = get_user_projects(db, current_user.id, page, per_page)
    return [ProjectListItem.model_validate(p) for p in projects]


@router.post("/", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_new_project(
    req: ProjectCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create a new project with text input. Processing starts automatically."""
    if len(req.text) > web_config.max_input_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long. Maximum {web_config.max_input_chars} characters."
        )
    project = create_project(db, current_user.id, req.title or "Untitled", req.text)
    return ProjectResponse.model_validate(project)


@router.post("/upload-epub", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def upload_epub(
    file: UploadFile,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload an EPUB file, extract text, and create a project."""
    if not file.filename or not file.filename.lower().endswith(".epub"):
        raise HTTPException(status_code=400, detail="Only .epub files are accepted")

    # Save uploaded file to temp location
    temp_fd, temp_path = tempfile.mkstemp(suffix=".epub")
    try:
        content = await file.read()
        with os.fdopen(temp_fd, "wb") as f:
            f.write(content)

        # Extract text from EPUB
        try:
            epub_content = extract_epub(temp_path)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Check char limit
        if epub_content.char_count > web_config.max_input_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Extracted text too long ({epub_content.char_count} chars). "
                       f"Maximum is {web_config.max_input_chars}."
            )

        # Use EPUB title or filename as project title
        project_title = epub_content.title or os.path.splitext(file.filename)[0]

        project = create_project(
            db, current_user.id, project_title, epub_content.full_text
        )

        return ProjectResponse.model_validate(project)

    finally:
        # Clean up temp file
        try:
            os.unlink(temp_path)
        except OSError:
            pass


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project_detail(
    project: Project = Depends(get_project_owner),
    db: Session = Depends(get_db),
):
    """Get project detail with all segments."""
    result = ProjectResponse.model_validate(project)
    segments = get_segments(db, project.id)
    from ..schemas.project import SegmentResponse
    result.segments = [SegmentResponse.model_validate(s) for s in segments]
    return result


@router.delete("/{project_id}")
def delete_project_endpoint(
    project: Project = Depends(get_project_owner),
    db: Session = Depends(get_db),
):
    """Delete a project and its audio files."""
    delete_project(db, project.id)
    return {"message": "Project deleted"}


@router.get("/{project_id}/audio")
def get_project_audio(
    project: Project = Depends(get_project_owner),
):
    """Stream the final audiobook WAV file."""
    if not project.final_audio_path:
        raise HTTPException(status_code=404, detail="Audio not yet generated")

    media_dir = web_config.media_dir / str(project.id)
    file_path = media_dir / project.final_audio_path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    return FileResponse(
        path=str(file_path),
        media_type="audio/wav",
        filename=f"{project.title}.wav",
    )


@router.get("/{project_id}/segment/{segment_id}/audio")
def get_segment_audio(
    project_id: int,
    segment_id: int,
    project: Project = Depends(get_project_owner),
    db: Session = Depends(get_db),
):
    """Stream a single segment's WAV file."""
    from ..services.project_service import get_segments
    segments = get_segments(db, project_id)
    seg = next((s for s in segments if s.id == segment_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found")
    if not seg.audio_path:
        raise HTTPException(status_code=404, detail="Segment audio not generated")

    file_path = web_config.media_dir / str(project_id) / seg.audio_path
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    return FileResponse(
        path=str(file_path),
        media_type="audio/wav",
        filename=f"seg_{seg.segment_index:04d}.wav",
    )


@router.put("/{project_id}/voice-mapping")
def update_voice_mapping_endpoint(
    req: VoiceMappingUpdate,
    project: Project = Depends(get_project_owner),
    db: Session = Depends(get_db),
):
    """Update voice mapping for a character and reset project for reprocessing."""
    import json
    current = {}
    if project.voice_mapping_json:
        try:
            current = json.loads(project.voice_mapping_json)
        except json.JSONDecodeError:
            pass
    current[req.character] = req.profile_name
    updated = update_voice_mapping(db, project.id, current)
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"message": "Voice mapping updated, project queued for reprocessing",
            "voice_mapping": current}


@router.post("/{project_id}/reprocess")
def reprocess_project(
    project: Project = Depends(get_project_owner),
    db: Session = Depends(get_db),
):
    """Re-run TTS synthesis using existing analysis."""
    from ..services.project_service import update_project_status
    update_project_status(db, project.id, "pending")
    return {"message": "Project queued for reprocessing"}
