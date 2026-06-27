"""SQLAlchemy database engine, session, and table initialization."""
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from .config import web_config

engine = create_engine(
    web_config.database_url,
    connect_args={"check_same_thread": False} if "sqlite" in web_config.database_url else {},
    echo=False,
)

# Enable WAL mode for SQLite (better concurrent read/write)
if "sqlite" in web_config.database_url:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


def init_db():
    """Create all tables if they don't exist."""
    from .models.user import User  # noqa: F401
    from .models.project import Project, Segment  # noqa: F401
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency: yield a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
