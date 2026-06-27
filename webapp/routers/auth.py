"""Auth API router — register, login, logout, me."""
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..dependencies import COOKIE_NAME, get_current_user
from ..models.user import User
from ..schemas.auth import (LoginRequest, RegisterRequest, TokenResponse,
                            UserResponse,
                            UpdateUsernameRequest, UpdateEmailRequest,
                            UpdatePasswordRequest)
from ..services.auth_service import (authenticate_user, create_access_token,
                                     create_user, get_user_by_email,
                                     get_user_by_username,
                                     update_username, update_email,
                                     update_password)

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _set_token_cookie(response: Response, token: str):
    """Set the JWT token as an httpOnly cookie."""
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,  # 24 hours
        secure=False,   # Set True in production with HTTPS
    )


@router.post("/register", response_model=TokenResponse)
def register(req: RegisterRequest, response: Response, db: Session = Depends(get_db)):
    """Register a new user account."""
    if get_user_by_username(db, req.username):
        raise HTTPException(status_code=400, detail="Username already taken")
    if get_user_by_email(db, req.email):
        raise HTTPException(status_code=400, detail="Email already registered")

    user = create_user(db, req.username, req.email, req.password)
    token = create_access_token(user.id, user.role)
    _set_token_cookie(response, token)
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest, response: Response, db: Session = Depends(get_db)):
    """Log in with username and password."""
    user = authenticate_user(db, req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    if user.is_banned:
        raise HTTPException(status_code=403, detail="Account has been suspended")

    token = create_access_token(user.id, user.role)
    _set_token_cookie(response, token)
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


@router.post("/logout")
def logout(response: Response):
    """Clear the auth cookie."""
    response.delete_cookie(COOKIE_NAME)
    return {"message": "Logged out"}


@router.get("/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)):
    """Return the current authenticated user's info."""
    return UserResponse.model_validate(current_user)


@router.put("/username", response_model=UserResponse)
def change_username(
    req: UpdateUsernameRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Change the current user's username."""
    user, error = update_username(db, current_user.id, req.username)
    if error:
        raise HTTPException(status_code=400, detail=error)
    return UserResponse.model_validate(user)


@router.put("/email", response_model=UserResponse)
def change_email(
    req: UpdateEmailRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Change the current user's email."""
    user, error = update_email(db, current_user.id, req.email)
    if error:
        raise HTTPException(status_code=400, detail=error)
    return UserResponse.model_validate(user)


@router.put("/password")
def change_password(
    req: UpdatePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Change the current user's password."""
    success, error = update_password(
        db, current_user.id, req.current_password, req.new_password
    )
    if not success:
        raise HTTPException(status_code=400, detail=error)
    return {"message": "Password updated successfully"}
