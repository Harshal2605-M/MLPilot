
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan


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


def list_plans_by_experiment(
    db: Session,
    experiment_id: UUID,
) -> list[ExperimentPlan]:
    statement = (
        select(ExperimentPlan)
        .where(ExperimentPlan.experiment_id == experiment_id)
        .order_by(ExperimentPlan.version.asc())
    )
    return list(db.scalars(statement).all())


def list_all(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    task_type: str | None = None,
    approval_status: str | None = None,
    execution_status: str | None = None,
) -> list[Experiment]:
    """
    Retrieve experiments with pagination.
    Newest experiments appear first.
    """

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = select(Experiment)
    statement = _apply_filters(
        statement, status, task_type, approval_status, execution_status
    )
    statement = (
        statement.order_by(Experiment.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_all(
    db: Session,
    status: str | None = None,
    task_type: str | None = None,
    approval_status: str | None = None,
    execution_status: str | None = None,
) -> int:
    """Count experiments matching the supplied filters."""
    statement = select(func.count()).select_from(Experiment)
    statement = _apply_filters(
        statement, status, task_type, approval_status, execution_status
    )
    return db.scalar(statement) or 0


def _apply_filters(
    statement,
    status: str | None,
    task_type: str | None,
    approval_status: str | None,
    execution_status: str | None,
):
    filters = (
        (Experiment.status, status),
        (Experiment.task_type, task_type),
        (Experiment.approval_status, approval_status),
        (Experiment.execution_status, execution_status),
    )
    for column, value in filters:
        if value is not None:
            statement = statement.where(column == value)
    return statement
