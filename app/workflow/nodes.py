
import json
import logging
from uuid import UUID

from langgraph.types import interrupt

from app.agent.experiment_planner import (
    generate_experiment_plan,
    revise_experiment_plan,
)
from app.ml.engine import run_baseline_experiment
from app.ml.ranking import validate_metric_configuration
from app.schemas.experiment_plan import ExperimentPlan
from app.services.advisor_evidence_service import NoEligibleAdvisorCandidates
from app.services.dataset_service import load_dataset
from app.services.execution_service import (
    persist_candidate_execution,
    rank_persisted_candidate_runs,
    update_experiment_execution_status,
)
from app.services.recommendation_service import advise_from_workflow_state
from app.services.workflow_persistence_service import (
    create_experiment_record,
    get_plan_version,
    record_approval_audit,
    save_plan_version,
)
from app.workflow.state import ExperimentState

logger = logging.getLogger(__name__)


def initialize_experiment(state: ExperimentState) -> dict:
    """Initialize workflow state and persist the experiment record."""

    experiment_id = create_experiment_record(dict(state))

    return {
        "experiment_id": str(experiment_id),
        "plan_version": 0,
        "current_plan_id": None,
        "plan_history": [],
        "approval_status": "pending",
        "execution_status": "not_started",
        "experiment_results": {},
    }


def generate_plan_node(state: ExperimentState) -> dict:
    """Generate an experiment plan using the M3 Experiment Planner."""

    response = generate_experiment_plan(
        use_case=state.get("use_case", ""),
        task_type=state["task_type"],
        dataset_intelligence=state["dataset_intelligence"],
    )

    if response.status == "needs_clarification":
        return {
            "clarification_question": response.clarification_question,
            "current_plan": None,
        }

    if response.plan is None:
        raise ValueError("Planner returned no plan.")

    return {
        "current_plan": response.plan,
        "plan_version": 1,
        "plan_history": [
            response.plan.model_dump()
        ],
        "clarification_question": "",
        "plan_created_by": "llm",
        "source_plan_id": None,
    }


def validate_plan_node(state: ExperimentState) -> dict:
    """Validate and persist the current immutable plan version."""

    plan = state.get("current_plan")

    if plan is None:
        raise ValueError("Cannot validate an empty experiment plan.")

    if plan.task_type != state["task_type"]:
        raise ValueError(
            "Experiment plan task type does not match detected task type."
        )

    metric_configuration = {
        "primary_metric": plan.primary_metric,
        "secondary_metric": plan.secondary_metric,
    }

    validate_metric_configuration(metric_configuration)

    if not plan.reasoning or len(plan.reasoning.strip()) < 10:
        raise ValueError("Plan reasoning must contain meaningful information.")

    # Revalidate checkpoint data as well as newly generated plans after the
    # workflow's established validation errors have been reported.
    plan = ExperimentPlan.model_validate(plan.model_dump())

    if not plan.candidate_models:
        raise ValueError(
            "Experiment plan has no candidate models. Revise the legacy "
            "plan to select supported candidates before approval."
        )

    experiment_id = state.get("experiment_id")
    version = state.get("plan_version")

    if not experiment_id:
        raise ValueError("Experiment ID is missing.")

    if not isinstance(version, int) or version < 1:
        raise ValueError("Invalid plan version.")

    created_by = state.get("plan_created_by") or "llm"

    if version == 1:
        source_plan_id = None
    else:
        source_plan_id = state.get("source_plan_id")

        if not source_plan_id:
            source_plan_id = state.get("current_plan_id")

        if not source_plan_id:
            raise ValueError(
                "Previous plan ID is required to persist a revised plan."
            )

    plan_id = save_plan_version(
        experiment_id=experiment_id,
        version=version,
        plan_data=plan.model_dump(),
        created_by=created_by,
        source_plan_id=source_plan_id,
    )

    return {
        "current_plan_id": str(plan_id),
        "approval_status": "pending",
        "plan_created_by": None,
        "source_plan_id": None,
    }


def route_after_plan(state: ExperimentState) -> str:
    """Determine the next node based on the planner response."""

    if state.get("clarification_question"):
        return "clarification"

    if state.get("current_plan") is not None:
        return "validate_plan"

    raise ValueError(
        "Planner returned neither a plan nor a clarification question."
    )


def clarification_node(state: ExperimentState) -> dict:
    """Mark the experiment as waiting for user clarification."""

    return {
        "approval_status": "pending",
    }


def await_approval_node(state: ExperimentState) -> dict:
    """Pause workflow and wait for human approval."""

    current_plan = state.get("current_plan")
    if current_plan is None:
        raise ValueError("Cannot request approval without an experiment plan.")

    user_decision = interrupt({
        "message": "Please review the experiment plan and choose an action.",
        "experiment_plan": current_plan.model_dump(),
        "plan_version": state["plan_version"],
        "available_actions": [
            "approve",
            "request_revision",
            "manual_edit",
            "reject",
            "cancel",
        ],
    })

    return {
        "user_feedback": user_decision,
    }


def process_approval_decision_node(state: ExperimentState) -> dict:
    """Validate and process the human approval decision."""

    decision = state.get("user_feedback")

    if not isinstance(decision, dict):
        raise TypeError("User decision must be a dictionary.")

    action = decision.get("action")

    valid_actions = {
        "approve",
        "request_revision",
        "manual_edit",
        "reject",
        "cancel",
    }

    if action not in valid_actions:
        raise ValueError(f"Invalid approval action: {action}")

    status_mapping = {
        "approve": "approved",
        "request_revision": "revision_requested",
        "manual_edit": "revision_requested",
        "reject": "rejected",
        "cancel": "cancelled",
    }

    if state.get("experiment_id") and state.get("current_plan_id"):
        try:
            record_approval_audit(state, action)
        except Exception as exc:  # noqa: BLE001 - audit mirror cannot gate checkpoint approval
            # Approval remains governed by the checkpoint; audit availability
            # must not become a second gate.
            logger.warning("Approval audit write failed (%s).", type(exc).__name__)

    return {
        "approval_status": status_mapping[action],
    }


def route_after_approval(state: ExperimentState) -> str:
    """Route workflow based on the human approval decision."""

    decision = state.get("user_feedback", {})
    action = decision.get("action")

    if action == "approve":
        return "execute_experiment"

    if action == "request_revision":
        return "ai_revision"

    if action == "manual_edit":
        return "manual_edit"

    if action == "reject":
        return "rejected"

    if action == "cancel":
        return "cancelled"

    raise ValueError(f"Cannot route invalid approval action: {action}")


def ai_revision_node(state: ExperimentState) -> dict:
    """Generate a revised experiment plan using AI feedback."""

    current_plan = state.get("current_plan")
    user_feedback = state.get("user_feedback")

    if current_plan is None:
        raise ValueError("No existing experiment plan to revise.")

    if not isinstance(user_feedback, dict):
        raise TypeError("Invalid user feedback.")

    if user_feedback.get("action") != "request_revision":
        raise ValueError("AI revision was not requested.")

    feedback_text = user_feedback.get("feedback")

    if not isinstance(feedback_text, str) or not feedback_text.strip():
        raise ValueError("Revision feedback must not be empty.")

    response = revise_experiment_plan(
        current_plan=current_plan,
        user_feedback=feedback_text,
        use_case=state["use_case"],
        task_type=state["task_type"],
        dataset_intelligence=state["dataset_intelligence"],
    )

    revised_plan = response.plan

    if revised_plan is None:
        raise ValueError("AI did not generate a revised plan.")

    new_version = state["plan_version"] + 1

    return {
        "current_plan": revised_plan,
        "plan_version": new_version,
        "plan_history": state.get("plan_history", [])
        + [revised_plan.model_dump()],
        "approval_status": "pending",
        "user_feedback": {},
        "plan_created_by": "llm",
        "source_plan_id": state.get("current_plan_id"),
    }


def manual_edit_node(state: ExperimentState) -> dict:
    """Apply user-provided edits to the experiment plan."""

    current_plan = state.get("current_plan")
    user_feedback = state.get("user_feedback")

    if current_plan is None:
        raise ValueError("No existing experiment plan to edit.")

    if not isinstance(user_feedback, dict):
        raise TypeError("Invalid user feedback.")

    if user_feedback.get("action") != "manual_edit":
        raise ValueError("Manual editing was not requested.")

    edits = user_feedback.get("edits")

    if not isinstance(edits, dict) or not edits:
        raise ValueError("Manual edits must be a non-empty dictionary.")

    allowed_fields = {
        "candidate_models",
        "primary_metric",
        "secondary_metric",
        "reasoning",
    }

    if not set(edits).issubset(allowed_fields):
        raise ValueError("Unsupported fields in manual edits.")

    updated_data = current_plan.model_dump()
    updated_data.update(edits)

    updated_plan = ExperimentPlan.model_validate(updated_data)

    if updated_plan.task_type != state["task_type"]:
        raise ValueError("Edited plan task type mismatch.")

    new_version = state["plan_version"] + 1

    return {
        "current_plan": updated_plan,
        "plan_version": new_version,
        "plan_history": state.get("plan_history", [])
        + [updated_plan.model_dump()],
        "approval_status": "pending",
        "user_feedback": {},
        "plan_created_by": "user",
        "source_plan_id": state.get("current_plan_id"),
    }


def execute_experiment_node(state: ExperimentState) -> dict:
    """Execute the ML experiment using the approved experiment plan."""

    if state["approval_status"] != "approved":
        raise ValueError(
            "Experiment cannot execute without human approval."
        )

    current_plan = state["current_plan"]

    if current_plan is None:
        raise ValueError("Approved experiment plan is missing.")

    if not current_plan.candidate_models:
        raise ValueError(
            "Approved plan has no candidate model selection. Create a new "
            "plan version with supported candidates before execution."
        )

    plan_id = state.get("current_plan_id")
    experiment_id = state.get("experiment_id")
    if not plan_id or not experiment_id:
        raise ValueError("Approved experiment plan persistence identifiers are missing.")
    saved_plan_data = get_plan_version(plan_id, experiment_id)
    if saved_plan_data is None:
        raise ValueError("Approved experiment plan version was not found.")
    approved_plan = ExperimentPlan.model_validate(saved_plan_data)
    if approved_plan.model_dump() != current_plan.model_dump():
        raise ValueError("Approved plan differs from its immutable persisted version.")
    current_plan = approved_plan

    update_experiment_execution_status(UUID(str(experiment_id)), "running")
    try:
        # 1. Load the stored dataset.
        df = load_dataset(state["dataset_reference"])

        # 2. Execute the approved candidate models deterministically.
        result = run_baseline_experiment(
            df=df,
            target_column=state["target_column"],
            selected_task_type=state["task_type"],
            use_case=state["use_case"],
            primary_metric=current_plan.primary_metric,
            secondary_metric=current_plan.secondary_metric,
            candidate_models=current_plan.candidate_models,
        )

        persisted = persist_candidate_execution(
            experiment_id=UUID(str(experiment_id)),
            plan_id=UUID(str(plan_id)),
            model_results=result["model_results"],
            preprocessing_config=result["preprocessing_config"],
            random_seed=result.get("random_seed"),
        )
    except Exception:
        update_experiment_execution_status(
            UUID(str(experiment_id)), "failed", completed=True
        )
        raise

    execution_status = (
        "completed" if result.get("successful_models", 0) > 0 else "failed"
    )
    ranking_status = "completed"
    try:
        result["ranking"] = rank_persisted_candidate_runs(
            persisted, result["metric_configuration"]
        )
    except Exception:  # noqa: BLE001 - rank failure must not alter completed execution
        ranking_status = "failed"
        result["ranking"] = {
            "ranking": [],
            "top_models": [],
            "excluded_models": {},
        }

    # 3. Convert M2 output into a JSON-safe summary.
    experiment_summary = build_experiment_summary(result)

    # Return independent execution and ranking states.
    return {
        "execution_status": execution_status,
        "ranking_status": ranking_status,
        "experiment_results": experiment_summary,
    }


def advisor_node(state: ExperimentState) -> dict:
    """Advise only after completed execution and deterministic ranking."""
    if (
        state.get("execution_status") != "completed"
        or state.get("ranking_status") != "completed"
    ):
        return {"advisor_status": "skipped", "recommendation_id": None}

    results = state.get("experiment_results") or {}
    ranking = results.get("ranking") or {}
    if not ranking.get("ranking"):
        return {"advisor_status": "skipped", "recommendation_id": None}

    try:
        recommendation = advise_from_workflow_state(dict(state))
        return {
            "advisor_status": recommendation.status,
            "recommendation_id": str(recommendation.recommendation_id),
            "recommended_run_id": (
                str(recommendation.recommended_run_id)
                if recommendation.recommended_run_id else None
            ),
            "advisor_error": recommendation.error_message,
        }
    except NoEligibleAdvisorCandidates:
        return {"advisor_status": "skipped", "recommendation_id": None}
    except Exception as exc:  # noqa: BLE001 - Advisor failure is isolated from execution/ranking
        return {
            "advisor_status": "failed",
            "recommendation_id": None,
            "recommended_run_id": None,
            "advisor_error": f"Advisor evidence or persistence failed ({type(exc).__name__}).",
        }


def selection_available(state: ExperimentState) -> bool:
    ranking = (state.get("experiment_results") or {}).get("ranking") or {}
    return bool(ranking.get("ranking"))


def selection_unavailable_node(state: ExperimentState) -> dict:
    return {"selection_status": "selection_unavailable"}


def selection_waiting_node(state: ExperimentState) -> dict:
    return {"selection_status": "waiting_for_selection"}


def await_model_selection_node(state: ExperimentState) -> dict:
    """Pause for the human choice after Advisor completion or failure."""
    ranking = (state.get("experiment_results") or {}).get("ranking") or {}
    candidates = ranking.get("ranking") or []
    if not candidates:
        return {"selection_status": "selection_unavailable"}
    payload = {
        "experiment_id": state.get("experiment_id"),
        "recommendation_id": (
            state.get("recommendation_id")
            if state.get("advisor_status") == "completed" else None
        ),
        "recommended_run_id": (
            state.get("recommended_run_id")
            if state.get("advisor_status") == "completed" else None
        ),
        "advisor_status": state.get("advisor_status"),
        "candidates": [
            {
                "run_id": item.get("run_id"),
                "model_key": item.get("model_key"),
                "model_name": item.get("model_name"),
                "rank_position": item.get("rank_position", item.get("rank")),
                "primary_metric_name": item.get("primary_metric_name"),
                "primary_metric": item.get("primary_metric"),
                "secondary_metric_name": item.get("secondary_metric_name"),
                "secondary_metric": item.get("secondary_metric"),
                "evaluation_evidence": item.get("evaluation_evidence", []),
            }
            for item in candidates[:3]
        ],
        "available_decisions": ["accept_recommendation", "select_candidate"],
    }
    decision = interrupt(payload)
    if not isinstance(decision, dict) or not decision.get("selection_id"):
        return {"selection_status": "selection_failed"}
    return {
        "selection_status": "selected",
        "selection_id": str(decision["selection_id"]),
        "selected_run_id": str(decision["selected_run_id"]),
        "recommendation_id": (
            str(decision["recommendation_id"])
            if decision.get("recommendation_id") else None
        ),
        "selection_decision": decision["decision_type"],
        "selected_model_key": decision.get("model_key"),
        "selected_model_name": decision.get("model_name"),
        "selected_model_config": decision.get("model_config"),
        "selected_preprocessing_config": decision.get("preprocessing_config"),
        "selected_plan_id": decision.get("plan_id"),
        "selected_plan_version": decision.get("plan_version"),
    }


def final_training_node(state: ExperimentState) -> dict:
    """Orchestrate full-data retraining from the persisted human choice."""
    if state.get("selection_status") != "selected" or not state.get("selection_id"):
        return {
            "artifact_status": "failed",
            "artifact_error": "A persisted human selection is required for final training.",
        }
    from app.services.artifact_service import generate_final_artifact

    try:
        artifact = generate_final_artifact(UUID(str(state["experiment_id"])))
        return {
            "artifact_status": "verified",
            "artifact_id": str(artifact.artifact_id),
            "final_run_id": str(artifact.final_run_id),
            "artifact_error": None,
        }
    except Exception as exc:
        logger.exception(
            "Final artifact generation failed for experiment %s",
            state.get("experiment_id"),
        )
        return {
            "artifact_status": "failed",
            "artifact_error": f"Final artifact generation failed ({type(exc).__name__}).",
        }


def build_experiment_summary(result: dict) -> dict:
    """Convert M2 output into a JSON-safe experiment summary."""

    model_results = {}

    for model_name, model_result in result["model_results"].items():
        model_results[model_name] = {
            "status": model_result["status"],
            "evaluation_metrics": model_result["evaluation_metrics"],
            "error": model_result["error"],
        }

    summary = {
        "status": result["status"],
        "task_type": result["task_type"],
        "target_column": result["target_column"],
        "use_case": result["use_case"],
        "metric_configuration": result["metric_configuration"],
        "ranking": result["ranking"],
        "successful_models": result["successful_models"],
        "failed_models": result["failed_models"],
        "total_models": result["total_models"],
        "model_results": model_results,
        "numerical_analysis": result["numerical_analysis"],
        "categorical_analysis": result["categorical_analysis"],
        "excluded_features": result["excluded_features"],
        "dataset_intelligence": result["dataset_intelligence"],
    }

    json.dumps(summary)
    return summary
