"""Web application configuration — reads from environment variables / .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from voxnovel.config import AppConfig

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class WebConfig:
    """Web-layer configuration wrapping the core AppConfig."""

    # Database
    database_url: str = field(default_factory=lambda: os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'voxnovel.db'}"))

    # JWT
    secret_key: str = field(default_factory=lambda: os.getenv(
        "SECRET_KEY", "voxnovel-dev-secret-change-in-production"))
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24  # 24 hours

    # Admin seed
    admin_username: str = field(default_factory=lambda: os.getenv("ADMIN_USERNAME", "admin"))
    admin_email: str = field(default_factory=lambda: os.getenv("ADMIN_EMAIL", "admin@voxnovel.com"))
    admin_password: str = field(default_factory=lambda: os.getenv("ADMIN_PASSWORD", "admin123"))

    # TTS backend for web
    tts_backend: str = field(default_factory=lambda: os.getenv("TTS_BACKEND", "mock"))

    # Media directory
    media_dir: Path = field(default_factory=lambda: BASE_DIR / "webapp" / "media" / "projects")

    # Limits
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "50000"))

    # App config (core)
    app: AppConfig = field(default_factory=AppConfig)

    def __post_init__(self):
        # Override TTS backend from env
        self.app.qwen_tts.backend = self.tts_backend
        # Set output/temp dirs relative to media
        self.app.output_dir = str(self.media_dir)
        self.app.temp_dir = str(BASE_DIR / "webapp" / "media" / ".temp")


# Module-level singleton
web_config = WebConfig()
