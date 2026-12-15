
import math
import re
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.ml.ranking import METRIC_MAPPING, rank_models
from app.models.experiment import Experiment
from app.models.model_run import ModelRun
from app.models.run_metric import RunMetric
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


def list_candidate_runs_with_metrics(
    db: Session, experiment_id: UUID, plan_id: UUID | None = None
):
    runs = execution_repository.list_candidate_runs(db, experiment_id, plan_id)
    metrics = execution_repository.get_metrics_by_runs(
        db, [run.run_id for run in runs]
    )
    by_run: dict[UUID, list[RunMetric]] = {run.run_id: [] for run in runs}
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
        "generated_at": datetime.now(UTC),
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


def persist_candidate_execution(
    experiment_id: UUID,
    plan_id: UUID,
    model_results: dict,
    preprocessing_config: dict,
    random_seed: int | None = None,
) -> list[tuple[ModelRun, list[RunMetric]]]:
    """Persist all candidate runs and successful-run metrics atomically.

    Stable run IDs make a repeated LangGraph execution for the same approved
    plan idempotent. The repository owns inserts/flushes; this service owns
    the transaction boundary.
    """
    persisted = []
    with SessionLocal.begin() as db:
        experiment = db.get(Experiment, experiment_id)
        if experiment is None:
            raise ValueError("Experiment does not exist.")

        for model_name, result in model_results.items():
            model_key = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
            run_id = uuid5(
                NAMESPACE_URL,
                f"mlpilot:candidate:{experiment_id}:{plan_id}:{model_key}",
            )
            run = execution_repository.get_run_by_id(db, run_id)

            if run is None:
                fitted_model = result.get("model")
                estimator = (
                    fitted_model.named_steps.get("model")
                    if fitted_model is not None
                    else None
                )
                model_config = (
                    _json_safe(estimator.get_params(deep=False))
                    if estimator is not None
                    else {}
                )
                started_at = result.get("started_at")
                completed_at = result.get("completed_at") or datetime.now(UTC)
                run = execution_repository.create_run(
                    db,
                    {
                        "run_id": run_id,
                        "experiment_id": experiment_id,
                        "plan_id": plan_id,
                        "run_type": "candidate",
                        "training_scope": "train",
                        "model_name": model_name,
                        "model_key": model_key,
                        "model_config": model_config,
                        "preprocessing_config": _json_safe(preprocessing_config),
                        "random_seed": (
                            random_seed
                            if random_seed is not None
                            else model_config.get("random_state")
                        ),
                        "status": result["status"],
                        "started_at": started_at,
                        "completed_at": completed_at,
                        "error_code": (
                            "model_execution_failed"
                            if result["status"] == "failed"
                            else None
                        ),
                        "error_message": result.get("error"),
                    },
                )
                metric_data = _metrics_for_persistence(
                    result.get("evaluation_metrics")
                    if result["status"] == "completed"
                    else None
                )
                if metric_data:
                    execution_repository.create_metrics(db, run_id, metric_data)
            else:
                if (
                    run.experiment_id != experiment_id
                    or run.plan_id != plan_id
                    or run.model_key != model_key
                    or run.run_type != "candidate"
                ):
                    raise ValueError("Persisted candidate run does not match this execution.")

            metrics = execution_repository.get_metrics_by_run(db, run_id)
            if run.status == "completed" and not metrics:
                raise ValueError("Persisted successful run has no metric records.")
            persisted.append((run, metrics))

        final_status = (
            "completed"
            if any(run.status == "completed" for run, _ in persisted)
            else "failed"
        )
        experiment.execution_status = final_status
        experiment.status = final_status
        experiment.completed_at = datetime.now(UTC)

    return persisted


def update_experiment_execution_status(
    experiment_id: UUID, status: str, *, completed: bool = False
) -> None:
    """Update the relational experiment status around graph execution."""
    allowed = {"running", "completed", "failed"}
    if status not in allowed:
        raise ValueError("Invalid experiment execution status.")
    with SessionLocal.begin() as db:
        experiment = db.get(Experiment, experiment_id)
        if experiment is None:
            raise ValueError("Experiment does not exist.")
        experiment.execution_status = status
        experiment.status = status
        if status == "running" and experiment.started_at is None:
            experiment.started_at = datetime.now(UTC)
        if completed:
            experiment.completed_at = datetime.now(UTC)


def rank_persisted_candidate_runs(persisted, metric_configuration: dict) -> dict:
    """Apply the existing deterministic ranker to persisted metric evidence."""
    model_results = {}
    runs_by_name = {}
    metrics_by_name = {}
    for run, metrics in persisted:
        runs_by_name[run.model_name] = run
        metrics_by_name[run.model_name] = metrics
        model_results[run.model_name] = {
            "status": run.status,
            "metrics": {
                metric.metric_name: metric.metric_value
                for metric in metrics
                if metric.metric_scope == "test"
            },
        }

    ranking = rank_models(model_results, metric_configuration, top_n=3)
    enriched = []
    for entry in ranking["ranking"]:
        run = runs_by_name[entry["model_name"]]
        metrics = metrics_by_name[entry["model_name"]]
        primary_name = METRIC_MAPPING[metric_configuration["primary_metric"]]
        secondary = metric_configuration.get("secondary_metric")
        secondary_name = METRIC_MAPPING[secondary] if secondary else None
        enriched.append({
            **entry,
            "rank_position": entry["rank"],
            "run_id": str(run.run_id),
            "experiment_id": str(run.experiment_id),
            "model_key": run.model_key,
            "execution_status": run.status,
            "primary_metric_name": primary_name,
            "secondary_metric_name": secondary_name,
            "evaluation_evidence": [
                {
                    "metric_name": metric.metric_name,
                    "metric_value": metric.metric_value,
                    "metric_scope": metric.metric_scope,
                    "metric_details": metric.metric_details,
                }
                for metric in metrics
            ],
        })
    return {
        **ranking,
        "ranking": enriched,
        "top_models": [entry["model_name"] for entry in enriched],
    }


def _metrics_for_persistence(evaluation_metrics: dict | None) -> list[dict]:
    if not evaluation_metrics:
        return []
    details = {
        key: evaluation_metrics[key]
        for key in ("class_metrics", "confusion_matrix", "class_labels")
        if key in evaluation_metrics
    }
    records = []
    for name, value in evaluation_metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        metric_details = details if name == "accuracy" and details else None
        records.append({
            "metric_name": name,
            "metric_value": float(value),
            "metric_scope": "test",
            "metric_details": _json_safe(metric_details) if metric_details else None,
        })
    return records


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return str(value)


def get_run_metrics(
    db: Session,
    run_id: UUID,
):
    """Retrieve metrics for a model run."""

    return execution_repository.get_metrics_by_run(
        db,
        run_id,
    )
