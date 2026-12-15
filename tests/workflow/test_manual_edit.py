
import pytest
from pydantic import ValidationError

from app.schemas.experiment_plan import ExperimentPlan
from app.workflow.nodes import manual_edit_node


@pytest.fixture
def current_plan():
    return ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression", "Random Forest"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning="Accuracy provides an overall classification measure.",
    )


@pytest.fixture
def base_state(current_plan):
    return {
        "current_plan": current_plan,
        "plan_version": 1,
        "plan_history": [
            current_plan.model_dump()
        ],
        "task_type": "classification",
        "user_feedback": {
            "action": "manual_edit",
            "edits": {
                "primary_metric": "recall"
            },
        },
    }


def test_valid_manual_edit(base_state):
    result = manual_edit_node(base_state)

    assert result["current_plan"].primary_metric == "recall"
    assert result["current_plan"].secondary_metric == "f1"
    assert result["current_plan"].candidate_models == [
        "Logistic Regression", "Random Forest"
    ]
    assert result["plan_version"] == 2
    assert result["approval_status"] == "pending"
    assert result["user_feedback"] == {}


def test_manual_edit_preserves_plan_history(base_state):
    result = manual_edit_node(base_state)

    assert len(result["plan_history"]) == 2
    assert result["plan_history"][0]["primary_metric"] == "accuracy"
    assert result["plan_history"][1]["primary_metric"] == "recall"


def test_missing_current_plan_raises_error(base_state):
    base_state["current_plan"] = None

    with pytest.raises(ValueError, match="No existing experiment plan"):
        manual_edit_node(base_state)


def test_invalid_user_feedback_raises_error(base_state):
    base_state["user_feedback"] = "invalid"

    with pytest.raises(TypeError, match="Invalid user feedback"):
        manual_edit_node(base_state)


def test_wrong_action_raises_error(base_state):
    base_state["user_feedback"] = {
        "action": "request_revision",
        "feedback": "Use recall as primary metric.",
    }

    with pytest.raises(ValueError, match="Manual editing was not requested"):
        manual_edit_node(base_state)


def test_empty_edits_raise_error(base_state):
    base_state["user_feedback"]["edits"] = {}

    with pytest.raises(ValueError, match="non-empty dictionary"):
        manual_edit_node(base_state)


def test_unsupported_edit_field_raises_error(base_state):
    base_state["user_feedback"]["edits"] = {
        "model_name": "RandomForest"
    }

    with pytest.raises(ValueError, match="Unsupported fields"):
        manual_edit_node(base_state)


def test_invalid_metric_raises_error(base_state):
    base_state["user_feedback"]["edits"] = {
        "primary_metric": "roc_auc"
    }

    with pytest.raises(ValidationError):
        manual_edit_node(base_state)


def test_duplicate_metrics_raise_error(base_state):
    base_state["user_feedback"]["edits"] = {
        "primary_metric": "f1"
    }

    with pytest.raises(ValidationError):
        manual_edit_node(base_state)
