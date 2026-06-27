"""Admin API router — user and project management."""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..dependencies import get_admin_user
from ..models.user import User
from ..schemas.auth import UserResponse
from ..schemas.project import ProjectListItem
from ..services.auth_service import (ban_user, delete_user, get_user_by_id,
                                     list_all_users, unban_user)
from ..services.project_service import (delete_project, get_all_projects,
                                        get_project)

router = APIRouter(prefix="/api/admin", tags=["admin"])


# ── User Management ──

@router.get("/users", response_model=list[UserResponse])
def admin_list_users(
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """List all users."""
    users = list_all_users(db)
    return [UserResponse.model_validate(u) for u in users]


@router.delete("/users/{user_id}")
def admin_delete_user(
    user_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Delete a user and all their projects."""
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot delete yourself")

    user = get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    delete_user(db, user_id)
    return {"message": f"User '{user.username}' deleted"}


@router.put("/users/{user_id}/ban")
def admin_ban_user(
    user_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Ban a user."""
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot ban yourself")

    user = ban_user(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"message": f"User '{user.username}' banned", "user": UserResponse.model_validate(user)}


@router.put("/users/{user_id}/unban")
def admin_unban_user(
    user_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Unban a user."""
    user = unban_user(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"message": f"User '{user.username}' unbanned", "user": UserResponse.model_validate(user)}


# ── Project Management ──

@router.get("/projects", response_model=list[ProjectListItem])
def admin_list_projects(
    page: int = Query(1, ge=1),
    per_page: int = Query(50, ge=1, le=200),
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """List all projects across all users."""
    projects = get_all_projects(db, page, per_page)
    return [ProjectListItem.model_validate(p) for p in projects]


@router.delete("/projects/{project_id}")
def admin_delete_project(
    project_id: int,
    admin: User = Depends(get_admin_user),
    db: Session = Depends(get_db),
):
    """Delete any project."""
    project = get_project(db, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    delete_project(db, project_id)
    return {"message": f"Project '{project.title}' deleted"}
