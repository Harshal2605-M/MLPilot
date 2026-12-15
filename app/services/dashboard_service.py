from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy.orm import Session

from app.repositories import execution_repository, recommendation_repository
from app.services import execution_service, experiment_service


def get_experiment_dashboard(db: Session, experiment_id: UUID):
    experiment = experiment_service.get_experiment(db, experiment_id)
    if experiment is None:
        return None

    plans = experiment_service.list_experiment_plans(db, experiment_id)
    run_summary = execution_repository.summarize_runs_by_experiment(
        db, experiment_id
    )
    candidate_statuses = {
        status: count
        for run_type, status, count in run_summary
        if run_type == "candidate"
    }
    candidate_count = sum(candidate_statuses.values())
    comparison = execution_service.build_experiment_comparison(db, experiment)
    final_run = execution_repository.get_latest_final_run(db, experiment_id)

    recommendations = recommendation_repository.list_recommendations_by_experiment(
        db, experiment_id, limit=1, offset=0
    )
    recommendation_data = None
    if recommendations:
        rec = recommendations[0]
        candidates = recommendation_repository.get_candidates_by_recommendation(
            db, rec.recommendation_id
        )
        recommended_run = (
            execution_repository.get_run_by_id(db, rec.recommended_run_id)
            if rec.recommended_run_id is not None else None
        )
        recommendation_data = {
            "recommendation_id": rec.recommendation_id,
            "status": rec.status,
            "recommended_run_id": rec.recommended_run_id,
            "recommended_model": recommended_run,
            "reasoning_summary": rec.reasoning_summary,
            "candidates": candidates[:3],
        }

    current_selection = recommendation_repository.get_current_selection(
        db, experiment_id
    )
    selection_history = recommendation_repository.list_selections_by_experiment(
        db, experiment_id, limit=20, offset=0
    )
    artifacts = recommendation_repository.list_artifacts_by_experiment(
        db, experiment_id
    )

    profile = experiment.dataset_profile
    overview = profile.get("dataset_overview") if isinstance(profile, dict) else None
    dataset = None
    if isinstance(overview, dict):
        dataset = {
            key: overview[key]
            for key in (
                "rows", "columns", "numerical_columns", "categorical_columns",
                "missing_values", "missing_target_values",
            ) if key in overview
        }
        for key in ("numerical_features", "categorical_features"):
            if key in profile:
                dataset[key] = profile[key]

    return {
        "experiment": experiment,
        "dataset": dataset,
        "plan_approval_status": experiment.approval_status,
        "plan_history": plans,
        "execution_overview": {
            "total_candidate_runs": candidate_count,
            "successful_runs": candidate_statuses.get("succeeded", 0)
                + candidate_statuses.get("completed", 0)
                + candidate_statuses.get("success", 0),
            "failed_runs": candidate_statuses.get("failed", 0),
            "running_runs": candidate_statuses.get("running", 0),
            "pending_runs": candidate_statuses.get("pending", 0),
            "status_counts": candidate_statuses,
        },
        "final_retraining_run": final_run,
        "model_performance": comparison["models"],
        "recommendation": recommendation_data,
        "current_selection": current_selection,
        "selection_history": selection_history,
        "artifacts": artifacts,
        "generated_at": datetime.now(timezone.utc),
    }
