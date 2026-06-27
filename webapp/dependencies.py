"""FastAPI dependency injection helpers."""
from typing import Optional

from fastapi import Cookie, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from .database import get_db
from .models.project import Project
from .models.user import User
from .services.auth_service import decode_access_token, get_user_by_id

COOKIE_NAME = "voxnovel_token"


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
    token: Optional[str] = Cookie(None, alias=COOKIE_NAME),
) -> User:
    """Extract and validate JWT from cookie, return the authenticated User.

    Raises 401 if token is missing, expired, or user not found/banned.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = int(payload.get("sub", 0))
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )

    user = get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    if user.is_banned:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account has been suspended",
        )

    return user


def get_admin_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Require the current user to be an admin. Raises 403 otherwise."""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user


def get_optional_user(
    request: Request,
    db: Session = Depends(get_db),
    token: Optional[str] = Cookie(None, alias=COOKIE_NAME),
) -> Optional[User]:
    """Get the current user if authenticated, or None — for pages that work both ways."""
    if not token:
        return None
    payload = decode_access_token(token)
    if payload is None:
        return None
    user_id = int(payload.get("sub", 0))
    if not user_id:
        return None
    user = get_user_by_id(db, user_id)
    if user and user.is_banned:
        return None
    return user


def get_project_owner(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Project:
    """Fetch a project and verify the current user is the owner (or admin).
    Raises 404 if project not found, 403 if not owner/admin.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.user_id != current_user.id and not current_user.is_admin:
        raise HTTPException(status_code=403, detail="Access denied")
    return project
