
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.experiment import Experiment


def create(
    db: Session,
    experiment_data: dict,
) -> Experiment:
    """
    Create and persist a new experiment.

    The caller manages the transaction.
    """

    experiment = Experiment(**experiment_data)

    db.add(experiment)
    db.flush()

    return experiment


def get_by_id(
    db: Session,
    experiment_id: UUID,
) -> Experiment | None:
    """
    Retrieve an experiment by its UUID.
    Returns None if it does not exist.
    """

    statement = select(Experiment).where(
        Experiment.experiment_id == experiment_id
    )

    return db.scalar(statement)


def list_all(
    db: Session,
    limit: int = 50,
    offset: int = 0,
) -> list[Experiment]:
    """
    Retrieve experiments with pagination.
    Newest experiments appear first.
    """

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = (
        select(Experiment)
        .order_by(Experiment.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())
