"""FastAPI application factory with lifespan management."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, web_config
from .database import init_db, SessionLocal
from .services.auth_service import seed_admin

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("webapp")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    # Startup
    logger.info("Initializing database...")
    init_db()
    logger.info("Database tables created")

    # Seed admin user
    db = SessionLocal()
    try:
        created = seed_admin(db)
        if created:
            logger.info("Admin user seeded (username: %s)", web_config.admin_username)
    finally:
        db.close()

    # Start background worker
    from .worker import BackgroundProcessingWorker
    worker = BackgroundProcessingWorker(poll_interval=2.0)
    worker.start()
    app.state.worker = worker

    # Ensure media directories exist
    web_config.media_dir.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "webapp" / "media" / ".temp").mkdir(parents=True, exist_ok=True)

    logger.info("VoxNovel Web is ready. Backend: %s", web_config.tts_backend)

    yield

    # Shutdown
    logger.info("Shutting down...")
    if hasattr(app.state, "worker"):
        app.state.worker.shutdown()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="VoxNovel Web",
        description="AI Multi-Character Audiobook Voice Synthesis",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Static files
    static_dir = BASE_DIR / "webapp" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # API Routers
    from .routers import auth, projects, admin, pages
    app.include_router(auth.router)
    app.include_router(projects.router)
    app.include_router(admin.router)
    app.include_router(pages.router)

    return app
