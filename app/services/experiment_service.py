
from uuid import UUID

from sqlalchemy.orm import Session

from app.repositories import experiment_repository


def create_experiment(
    db: Session,
    experiment_data: dict,
):
    """Create an experiment and commit the transaction."""

    try:
        experiment = experiment_repository.create(
            db,
            experiment_data,
        )

        db.commit()
        db.refresh(experiment)

        return experiment

    except Exception:
        db.rollback()
        raise


def get_experiment(
    db: Session,
    experiment_id: UUID,
):
    """Retrieve an experiment by its UUID."""

    return experiment_repository.get_by_id(
        db,
        experiment_id,
    )


def list_experiments(
    db: Session,
    limit: int = 50,
    offset: int = 0,
):
    """Retrieve paginated experiment history."""

    return experiment_repository.list_all(
        db,
        limit=limit,
        offset=offset,
    )
