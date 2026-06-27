"""Background processing worker — polls DB for pending projects."""
import logging
import threading
import time

from .database import SessionLocal
from .models.project import Project

logger = logging.getLogger(__name__)


class BackgroundProcessingWorker(threading.Thread):
    """Polls the database for pending projects and processes them sequentially.

    Runs as a daemon thread, so it will be terminated when the main process exits.
    Sequential processing is intentional — TTS is GPU-bound, and concurrent
    processing would cause OOM errors.
    """

    def __init__(self, poll_interval: float = 2.0):
        super().__init__(daemon=True, name="voxnovel-worker")
        self._poll_interval = poll_interval
        self._stop_event = threading.Event()

    def run(self):
        logger.info("Background worker started (poll interval: %.1fs)", self._poll_interval)
        while not self._stop_event.is_set():
            db = SessionLocal()
            try:
                project = (
                    db.query(Project)
                    .filter(Project.status == "pending")
                    .order_by(Project.created_at.asc())
                    .first()
                )
                if project:
                    logger.info("Worker picked up project %d", project.id)
                    from .services.synthesis_service import process_project
                    process_project(project.id)
            except Exception:
                logger.exception("Worker: unexpected error processing project")
            finally:
                db.close()

            # Sleep with interrupt support
            self._stop_event.wait(self._poll_interval)

        logger.info("Background worker stopped")

    def shutdown(self):
        """Signal the worker to stop after the current iteration."""
        logger.info("Shutting down background worker...")
        self._stop_event.set()
