
from sqlalchemy.orm import Session, sessionmaker

from app.db.engine import engine

SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db():
    """
    Provide a database session and close it after use.
    """

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
