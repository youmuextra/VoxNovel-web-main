"""Server-rendered HTML page routes."""
import json
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from ..config import BASE_DIR
from ..database import get_db
from ..dependencies import get_admin_user, get_current_user, get_optional_user
from ..models.user import User
from ..services.auth_service import list_all_users
from ..services.project_service import get_all_projects, get_segments, get_user_projects

router = APIRouter(tags=["pages"])

# Module-level Jinja2 templates instance
_templates_dir = str(BASE_DIR / "webapp" / "templates")
templates = Jinja2Templates(directory=_templates_dir)


# ── Public Pages ──

@router.get("/")
def landing_page(request: Request, user: Optional[User] = Depends(get_optional_user)):
    """Landing page — redirects to dashboard if already logged in."""
    if user:
        return RedirectResponse(url="/dashboard")
    return templates.TemplateResponse(request, "landing.html")


@router.get("/login")
def login_page(request: Request, user: Optional[User] = Depends(get_optional_user)):
    """Login page."""
    if user:
        return RedirectResponse(url="/dashboard")
    return templates.TemplateResponse(request, "login.html")


@router.get("/register")
def register_page(request: Request, user: Optional[User] = Depends(get_optional_user)):
    """Registration page."""
    if user:
        return RedirectResponse(url="/dashboard")
    return templates.TemplateResponse(request, "register.html")


# ── User Pages ──

@router.get("/profile")
def profile_page(request: Request, current_user: User = Depends(get_current_user)):
    """User profile settings page."""
    return templates.TemplateResponse(request, "profile.html", {
        "user": current_user,
    })


@router.get("/dashboard")
def dashboard_page(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """User dashboard — project list and new project form."""
    projects = get_user_projects(db, current_user.id)
    return templates.TemplateResponse(request, "dashboard.html", {
        "user": current_user,
        "projects": projects,
        "max_input_chars": 50000,
    })


@router.get("/project/{project_id}")
def project_detail_page(
    project_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Project detail page."""
    from ..dependencies import get_project_owner
    from voxnovel.config import AppConfig

    project = get_project_owner(project_id, current_user, db)
    segments = get_segments(db, project_id)

    # Get available voice profiles
    app_config = AppConfig()
    profiles = [p.name for p in app_config.voice_profiles]

    # Parse voice mapping JSON
    voice_mapping = {}
    if project.voice_mapping_json:
        try:
            voice_mapping = json.loads(project.voice_mapping_json)
        except json.JSONDecodeError:
            pass

    return templates.TemplateResponse(request, "project_detail.html", {
        "user": current_user,
        "project": project,
        "segments": segments,
        "voice_profiles": profiles,
        "voice_mapping": voice_mapping,
    })


# ── Admin Pages ──

@router.get("/admin/users")
def admin_users_page(
    request: Request,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Admin user management page."""
    users = list_all_users(db)
    return templates.TemplateResponse(request, "admin/users.html", {
        "user": admin,
        "users": users,
    })


@router.get("/admin/projects")
def admin_projects_page(
    request: Request,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Admin project management page."""
    projects = get_all_projects(db)
    return templates.TemplateResponse(request, "admin/projects.html", {
        "user": admin,
        "projects": projects,
    })
