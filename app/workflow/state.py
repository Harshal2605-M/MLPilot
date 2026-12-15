
from typing import Any, Literal, TypedDict

from app.schemas.experiment_plan import ExperimentPlan


class ExperimentState(TypedDict, total=False):
    # Experiment identification
    experiment_id: str

    # Dataset information
    dataset_reference: str
    dataset_hash: str
    dataset_filename: str
    dataset_size_bytes: int
    target_column: str
    use_case: str

    # Dataset analysis
    task_type: Literal["classification", "regression"]
    dataset_intelligence: dict[str, Any]

    # Experiment planning
    current_plan: ExperimentPlan | None
    current_plan_id: str | None
    plan_version: int
    plan_history: list[dict[str, Any]]
    clarification_question: str

    # Plan persistence metadata
    plan_created_by: Literal["system", "user", "llm"] | None
    source_plan_id: str | None

    # Human-in-the-loop decisions
    user_feedback: dict[str, Any]
    approval_status: Literal[
        "pending",
        "approved",
        "revision_requested",
        "rejected",
        "cancelled",
    ]

    # Experiment execution
    execution_status: Literal[
        "not_started",
        "running",
        "completed",
        "failed",
    ]
    ranking_status: Literal["not_started", "completed", "failed"]
    experiment_results: dict[str, Any]

    # Advisor lifecycle is independent of execution and deterministic ranking.
    advisor_status: Literal["not_started", "pending", "running", "completed", "failed", "skipped"]
    recommendation_id: str | None
    recommended_run_id: str | None
    advisor_error: str | None

    # Human model selection lifecycle (separate from plan approval).
    selection_status: Literal[
        "not_started", "waiting_for_selection", "selected",
        "selection_failed", "selection_unavailable",
    ]
    selection_id: str | None
    selected_run_id: str | None
    selection_decision: Literal[
        "accepted_recommendation", "overrode_recommendation",
        "selected_without_recommendation",
    ] | None
    selected_model_key: str | None
    selected_model_name: str | None
    selected_model_config: dict[str, Any] | None
    selected_preprocessing_config: dict[str, Any] | None
    selected_plan_id: str | None
    selected_plan_version: int | None

    # M5.10 full-data training and artifact lifecycle.
    artifact_status: Literal["not_started", "generating", "verified", "failed"]
    artifact_id: str | None
    final_run_id: str | None
    artifact_error: str | None
