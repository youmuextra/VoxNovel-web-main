"""Project-related Pydantic schemas."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    title: Optional[str] = None
    text: str = Field(min_length=1)


class SegmentResponse(BaseModel):
    id: int
    segment_index: int
    segment_type: str
    character: str
    text: str
    emotion: str
    subtext: Optional[str] = None
    scene_id: int
    voice_profile: Optional[str] = None
    speaker_id: Optional[str] = None
    audio_path: Optional[str] = None
    duration_ms: Optional[float] = None
    success: bool
    error_message: Optional[str] = None

    model_config = {"from_attributes": True}


class ProjectResponse(BaseModel):
    id: int
    user_id: int
    title: str
    status: str
    error_message: Optional[str] = None
    progress_current: int
    progress_total: int
    character_count: Optional[int] = None
    segment_count: Optional[int] = None
    total_duration_ms: Optional[float] = None
    final_audio_path: Optional[str] = None
    voice_mapping_json: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    segments: list[SegmentResponse] = []

    model_config = {"from_attributes": True}


class ProjectListItem(BaseModel):
    id: int
    user_id: int
    title: str
    status: str
    progress_current: int
    progress_total: int
    character_count: Optional[int] = None
    segment_count: Optional[int] = None
    total_duration_ms: Optional[float] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class VoiceMappingUpdate(BaseModel):
    character: str
    profile_name: str
