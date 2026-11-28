
from psycopg_pool import ConnectionPool

from app.config import settings


def create_connection_pool() -> ConnectionPool:
    """
    Create a PostgreSQL connection pool.

    The pool is created in a closed state.
    The application lifecycle will open and close it.
    """

    pool = ConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        timeout=10,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
        },
        open=False,
    )

    return pool
