
import math
from uuid import UUID

from sqlalchemy import select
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
) -> list[ModelRun]:
    """Retrieve model runs belonging to an experiment."""

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = (
        select(ModelRun)
        .where(ModelRun.experiment_id == experiment_id)
        .order_by(ModelRun.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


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
