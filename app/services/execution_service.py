
from datetime import datetime, timezone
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
    status: str | None = None,
    run_type: str | None = None,
    training_scope: str | None = None,
    model_key: str | None = None,
):
    """Retrieve paginated runs for an experiment."""

    return execution_repository.list_runs_by_experiment(
        db,
        experiment_id,
        limit=limit,
        offset=offset,
        status=status,
        run_type=run_type,
        training_scope=training_scope,
        model_key=model_key,
    )


def count_experiment_runs(
    db: Session, experiment_id: UUID, **filters
):
    return execution_repository.count_runs_by_experiment(
        db, experiment_id, **filters
    )


def list_candidate_runs_with_metrics(db: Session, experiment_id: UUID):
    runs = execution_repository.list_candidate_runs(db, experiment_id)
    metrics = execution_repository.get_metrics_by_runs(
        db, [run.run_id for run in runs]
    )
    by_run = {run.run_id: [] for run in runs}
    for metric in metrics:
        by_run[metric.run_id].append(metric)
    return [(run, by_run[run.run_id]) for run in runs]


def build_experiment_comparison(db: Session, experiment):
    from app.repositories import recommendation_repository

    run_metrics = list_candidate_runs_with_metrics(db, experiment.experiment_id)
    latest = recommendation_repository.list_recommendations_by_experiment(
        db, experiment.experiment_id, limit=1, offset=0
    )
    recommendation_data = None
    ranks = {}
    if latest:
        recommendation = latest[0]
        candidates = recommendation_repository.get_candidates_by_recommendation(
            db, recommendation.recommendation_id
        )
        ranks = {candidate.run_id: candidate.rank_position for candidate in candidates}
        recommendation_data = {
            "recommendation_id": recommendation.recommendation_id,
            "plan_id": recommendation.plan_id,
            "status": recommendation.status,
            "recommended_run_id": recommendation.recommended_run_id,
            "reasoning_summary": recommendation.reasoning_summary,
            "created_at": recommendation.created_at,
            "candidates": candidates,
        }

    models = []
    for run, metrics in run_metrics:
        models.append({
            "run_id": run.run_id,
            "plan_id": run.plan_id,
            "model_name": run.model_name,
            "model_key": run.model_key,
            "run_status": run.status,
            "run_type": run.run_type,
            "training_scope": run.training_scope,
            "metrics": metrics,
            "failure_information": (
                {"error_code": run.error_code, "error_message": run.error_message}
                if run.status == "failed" or run.error_code or run.error_message
                else None
            ),
            "rank_position": ranks.get(run.run_id),
        })
    return {
        "experiment": {
            "experiment_id": experiment.experiment_id,
            "name": experiment.name,
            "task_type": experiment.task_type,
            "target_column": experiment.target_column,
        },
        "comparison_status": "available" if models else "no_runs",
        "models": models,
        "recommendation": recommendation_data,
        "generated_at": datetime.now(timezone.utc),
    }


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
