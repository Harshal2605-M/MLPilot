
from uuid import UUID

from sqlalchemy.orm import Session

from app.repositories import execution_repository


def create_model_run(
    db: Session,
    run_data: dict,
):
    """Create a model run and commit the transaction."""

    try:
        run = execution_repository.create_run(
            db,
            run_data,
        )

        db.commit()
        db.refresh(run)

        return run

    except Exception:
        db.rollback()
        raise


def get_model_run(
    db: Session,
    run_id: UUID,
):
    """Retrieve a model run by its UUID."""

    return execution_repository.get_run_by_id(
        db,
        run_id,
    )


def list_experiment_runs(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
):
    """Retrieve paginated runs for an experiment."""

    return execution_repository.list_runs_by_experiment(
        db,
        experiment_id,
        limit=limit,
        offset=offset,
    )


def update_model_run_status(
    db: Session,
    run_id: UUID,
    updates: dict,
):
    """Update model-run execution status."""

    try:
        run = execution_repository.update_run_status(
            db,
            run_id,
            updates,
        )

        if run is None:
            return None

        db.commit()
        db.refresh(run)

        return run

    except Exception:
        db.rollback()
        raise


def save_run_metrics(
    db: Session,
    run_id: UUID,
    metrics: list[dict],
):
    """
    Save metrics for a model run.

    All metric records are committed together.
    """

    try:
        metric_records = execution_repository.create_metrics(
            db,
            run_id,
            metrics,
        )

        db.commit()

        return metric_records

    except Exception:
        db.rollback()
        raise


def get_run_metrics(
    db: Session,
    run_id: UUID,
):
    """Retrieve metrics for a model run."""

    return execution_repository.get_metrics_by_run(
        db,
        run_id,
    )
