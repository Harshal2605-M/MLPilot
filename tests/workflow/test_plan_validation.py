
from uuid import UUID

import pytest

from app.schemas.experiment_plan import ExperimentPlan
from app.workflow.nodes import validate_plan_node

MOCK_EXPERIMENT_ID = "00000000-0000-0000-0000-000000000010"
MOCK_PLAN_ID = UUID("00000000-0000-0000-0000-000000000011")


def create_valid_state():
    plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning=(
            "Accuracy measures overall correctness, "
            "while F1 balances precision and recall."
        ),
    )

    return {
        "experiment_id": MOCK_EXPERIMENT_ID,
        "task_type": "classification",
        "current_plan": plan,
        "plan_version": 1,
    }


def test_valid_plan_passes_validation(monkeypatch):
    def mock_save_plan_version(
        experiment_id,
        version,
        plan_data,
        created_by="llm",
        source_plan_id=None,
    ):
        return MOCK_PLAN_ID

    monkeypatch.setattr(
        "app.workflow.nodes.save_plan_version",
        mock_save_plan_version,
    )

    state = create_valid_state()

    result = validate_plan_node(state)

    assert result["approval_status"] == "pending"
    assert result["current_plan_id"] == str(MOCK_PLAN_ID) or (
        result["current_plan_id"] == MOCK_PLAN_ID
    )


def test_missing_plan_raises_error():
    state = {
        "task_type": "classification",
        "current_plan": None,
    }

    with pytest.raises(
        ValueError,
        match="Cannot validate an empty experiment plan",
    ):
        validate_plan_node(state)


def test_task_type_mismatch_raises_error():
    plan = ExperimentPlan(
        task_type="regression",
        candidate_models=["Linear Regression"],
        primary_metric="rmse",
        secondary_metric="mae",
        reasoning=(
            "RMSE measures prediction error, "
            "while MAE provides an additional error measure."
        ),
    )

    state = {
        "task_type": "classification",
        "current_plan": plan,
    }

    with pytest.raises(
        ValueError,
        match="Experiment plan task type does not match detected task type",
    ):
        validate_plan_node(state)


def test_unsupported_metric_raises_error():
    plan = ExperimentPlan.model_construct(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="roc_auc",
        secondary_metric="f1",
        reasoning=(
            "ROC AUC measures classification performance "
            "across different decision thresholds."
        ),
    )

    state = {
        "task_type": "classification",
        "current_plan": plan,
    }

    with pytest.raises(
        ValueError,
        match="Unsupported primary metric: roc_auc",
    ):
        validate_plan_node(state)


def test_invalid_reasoning_raises_error():
    plan = ExperimentPlan.model_construct(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning="Too short",
    )

    state = {
        "task_type": "classification",
        "current_plan": plan,
    }

    with pytest.raises(
        ValueError,
        match="Plan reasoning must contain meaningful information",
    ):
        validate_plan_node(state)
