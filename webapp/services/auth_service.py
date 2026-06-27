"""Authentication service — password hashing, JWT token management, user CRUD."""
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from ..config import web_config
from ..models.user import User


def hash_password(plain: str) -> str:
    """Hash a plain-text password using bcrypt."""
    # Truncate to 72 bytes (bcrypt limit)
    plain_bytes = plain.encode("utf-8")[:72]
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(plain_bytes, salt).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain-text password against its bcrypt hash."""
    plain_bytes = plain.encode("utf-8")[:72]
    return bcrypt.checkpw(plain_bytes, hashed.encode("utf-8"))


def create_access_token(user_id: int, role: str) -> str:
    """Create a JWT access token with user ID and role claims."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=web_config.jwt_expire_minutes)
    payload = {
        "sub": str(user_id),
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, web_config.secret_key, algorithm=web_config.jwt_algorithm)


def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT token. Returns payload dict or None if invalid."""
    try:
        payload = jwt.decode(
            token, web_config.secret_key, algorithms=[web_config.jwt_algorithm]
        )
        return payload
    except JWTError:
        return None


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    """Get a user by their ID."""
    return db.query(User).filter(User.id == user_id).first()


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    """Get a user by their username."""
    return db.query(User).filter(User.username == username).first()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """Get a user by their email."""
    return db.query(User).filter(User.email == email).first()


def create_user(db: Session, username: str, email: str, password: str,
                role: str = "user") -> User:
    """Create a new user with hashed password."""
    user = User(
        username=username,
        email=email,
        hashed_password=hash_password(password),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, username: str, password: str) -> Optional[User]:
    """Authenticate a user by username and password. Returns None if invalid."""
    user = get_user_by_username(db, username)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    if user.is_banned:
        return None
    return user


def update_username(db: Session, user_id: int, new_username: str) -> tuple[Optional[User], Optional[str]]:
    """Update a user's username. Returns (user, error_message)."""
    existing = db.query(User).filter(User.username == new_username).first()
    if existing and existing.id != user_id:
        return None, "Username already taken"
    user = get_user_by_id(db, user_id)
    if user:
        user.username = new_username
        db.commit()
        db.refresh(user)
    return user, None


def update_email(db: Session, user_id: int, new_email: str) -> tuple[Optional[User], Optional[str]]:
    """Update a user's email. Returns (user, error_message)."""
    existing = db.query(User).filter(User.email == new_email).first()
    if existing and existing.id != user_id:
        return None, "Email already registered"
    user = get_user_by_id(db, user_id)
    if user:
        user.email = new_email
        db.commit()
        db.refresh(user)
    return user, None


def update_password(db: Session, user_id: int, current_password: str,
                     new_password: str) -> tuple[bool, Optional[str]]:
    """Update a user's password. Returns (success, error_message)."""
    user = get_user_by_id(db, user_id)
    if not user:
        return False, "User not found"
    if not verify_password(current_password, user.hashed_password):
        return False, "Current password is incorrect"
    user.hashed_password = hash_password(new_password)
    db.commit()
    return True, None


def list_all_users(db: Session) -> list[User]:
    """List all users, ordered by creation date."""
    return db.query(User).order_by(User.created_at.desc()).all()


def ban_user(db: Session, user_id: int) -> Optional[User]:
    """Ban a user by ID."""
    user = get_user_by_id(db, user_id)
    if user:
        user.is_banned = True
        db.commit()
        db.refresh(user)
    return user


def unban_user(db: Session, user_id: int) -> Optional[User]:
    """Unban a user by ID."""
    user = get_user_by_id(db, user_id)
    if user:
        user.is_banned = False
        db.commit()
        db.refresh(user)
    return user


def delete_user(db: Session, user_id: int) -> bool:
    """Delete a user by ID. Returns True if deleted, False if not found."""
    user = get_user_by_id(db, user_id)
    if user:
        db.delete(user)
        db.commit()
        return True
    return False


def seed_admin(db: Session):
    """Create the default admin user if it doesn't already exist."""
    existing = get_user_by_username(db, web_config.admin_username)
    if not existing:
        create_user(
            db,
            username=web_config.admin_username,
            email=web_config.admin_email,
            password=web_config.admin_password,
            role="admin",
        )
        return True
    return False
