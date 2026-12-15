from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url

from app.config import settings


def create_db_engine() -> Engine:
    """
    Create the SQLAlchemy engine for MLPilot application data.
    """

    database_url = make_url(settings.database_url)

    if database_url.drivername == "postgresql":
        database_url = database_url.set(
            drivername="postgresql+psycopg"
        )

    engine = create_engine(
        database_url,
        pool_size=5,
        max_overflow=5,
        pool_timeout=10,
        pool_pre_ping=True,
    )

    return engine


engine = create_db_engine()