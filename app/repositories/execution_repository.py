
import math
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.model_run import ModelRun
from app.models.run_metric import RunMetric


def create_run(
    db: Session,
    run_data: dict,
) -> ModelRun:
    """
    Create and persist a model run.
    The caller manages the transaction.
    """

    run = ModelRun(**run_data)

    db.add(run)
    db.flush()

    return run


def get_run_by_id(
    db: Session,
    run_id: UUID,
) -> ModelRun | None:
    """Retrieve a model run by its UUID."""

    statement = select(ModelRun).where(
        ModelRun.run_id == run_id
    )

    return db.scalar(statement)


def list_runs_by_experiment(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    run_type: str | None = None,
    training_scope: str | None = None,
    model_key: str | None = None,
) -> list[ModelRun]:
    """Retrieve model runs belonging to an experiment."""

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = select(ModelRun).where(ModelRun.experiment_id == experiment_id)
    statement = _apply_run_filters(
        statement, status, run_type, training_scope, model_key
    )
    statement = (
        statement.order_by(ModelRun.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_runs_by_experiment(
    db: Session,
    experiment_id: UUID,
    status: str | None = None,
    run_type: str | None = None,
    training_scope: str | None = None,
    model_key: str | None = None,
) -> int:
    statement = select(func.count()).select_from(ModelRun).where(
        ModelRun.experiment_id == experiment_id
    )
    statement = _apply_run_filters(
        statement, status, run_type, training_scope, model_key
    )
    return db.scalar(statement) or 0


def list_candidate_runs(
    db: Session, experiment_id: UUID, plan_id: UUID | None = None
) -> list[ModelRun]:
    """Return candidate evaluation runs, excluding final retraining runs."""
    statement = (
        select(ModelRun)
        .where(ModelRun.experiment_id == experiment_id)
        .where(ModelRun.run_type == "candidate")
        .order_by(ModelRun.created_at.asc())
    )
    if plan_id is not None:
        statement = statement.where(ModelRun.plan_id == plan_id)
    return list(db.scalars(statement).all())


def summarize_runs_by_experiment(
    db: Session, experiment_id: UUID
) -> list[tuple[str, str, int]]:
    statement = (
        select(ModelRun.run_type, ModelRun.status, func.count())
        .where(ModelRun.experiment_id == experiment_id)
        .group_by(ModelRun.run_type, ModelRun.status)
    )
    return [(run_type, status, count) for run_type, status, count in db.execute(statement)]


def get_latest_final_run(
    db: Session, experiment_id: UUID
) -> ModelRun | None:
    statement = (
        select(ModelRun)
        .where(ModelRun.experiment_id == experiment_id)
        .where(
            ModelRun.run_type.in_(
                ["final", "final_training", "final_retraining", "retraining"]
            )
        )
        .order_by(ModelRun.created_at.desc())
        .limit(1)
    )
    return db.scalar(statement)


def _apply_run_filters(statement, status, run_type, training_scope, model_key):
    for column, value in (
        (ModelRun.status, status),
        (ModelRun.run_type, run_type),
        (ModelRun.training_scope, training_scope),
        (ModelRun.model_key, model_key),
    ):
        if value is not None:
            statement = statement.where(column == value)
    return statement


def update_run_status(
    db: Session,
    run_id: UUID,
    updates: dict,
) -> ModelRun | None:
    """
    Update execution-related fields of a model run.

    Allowed fields:
    status, started_at, completed_at,
    error_code, error_message.

    The caller manages the transaction.
    """

    allowed_fields = {
        "status",
        "started_at",
        "completed_at",
        "error_code",
        "error_message",
    }

    invalid_fields = set(updates) - allowed_fields

    if invalid_fields:
        raise ValueError(
            f"Invalid run update fields: {sorted(invalid_fields)}"
        )

    run = get_run_by_id(db, run_id)

    if run is None:
        return None

    for field, value in updates.items():
        setattr(run, field, value)

    db.flush()

    return run


def create_metrics(
    db: Session,
    run_id: UUID,
    metrics: list[dict],
) -> list[RunMetric]:
    """
    Create metrics for a model run.

    Rejects non-finite metric values.
    The caller manages the transaction.
    """

    metric_records = []

    for metric_data in metrics:
        metric_value = metric_data.get("metric_value")

        if (
            not isinstance(metric_value, (int, float))
            or isinstance(metric_value, bool)
            or not math.isfinite(metric_value)
        ):
            raise ValueError(
                "Metric values must be finite numbers."
            )

        record = RunMetric(
            run_id=run_id,
            **metric_data,
        )

        metric_records.append(record)

    db.add_all(metric_records)
    db.flush()

    return metric_records


def get_metrics_by_run(
    db: Session,
    run_id: UUID,
) -> list[RunMetric]:
    """Retrieve all metrics associated with a model run."""

    statement = (
        select(RunMetric)
        .where(RunMetric.run_id == run_id)
        .order_by(
            RunMetric.metric_scope,
            RunMetric.metric_name,
        )
    )

    return list(db.scalars(statement).all())


def get_metrics_by_runs(db: Session, run_ids: list[UUID]) -> list[RunMetric]:
    """Retrieve metrics for multiple runs with one query."""
    if not run_ids:
        return []
    statement = (
        select(RunMetric)
        .where(RunMetric.run_id.in_(run_ids))
        .order_by(RunMetric.run_id, RunMetric.metric_scope, RunMetric.metric_name)
    )
    return list(db.scalars(statement).all())
