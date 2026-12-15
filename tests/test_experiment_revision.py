
from unittest.mock import MagicMock, patch

import pytest

from app.agent.experiment_planner import revise_experiment_plan
from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse


@pytest.fixture
def current_plan():
    return ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning="Accuracy provides a general measure of classification performance.",
    )


@pytest.fixture
def dataset_intelligence():
    return {
        "dataset_overview": {
            "rows": 1000,
            "columns": 8,
        },
        "target_analysis": {
            "class_distribution": {
                "0": 600,
                "1": 400,
            }
        },
    }


@pytest.fixture
def valid_response():
    revised_plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Random Forest"],
        primary_metric="f1",
        secondary_metric="recall",
        reasoning="F1 balances precision and recall for this classification task.",
    )

    return PlannerResponse(
        status="plan_generated",
        plan=revised_plan,
    )


def test_valid_revision(
    current_plan,
    dataset_intelligence,
    valid_response,
):
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()

    mock_llm.with_structured_output.return_value = mock_structured_llm
    mock_structured_llm.invoke.return_value = valid_response

    with patch(
        "app.agent.experiment_planner.get_llm",
        return_value=mock_llm,
    ):
        response = revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Use F1 as the primary metric.",
            use_case="Predict customer churn",
            task_type="classification",
            dataset_intelligence=dataset_intelligence,
        )

    assert response.status == "plan_generated"
    assert response.plan.primary_metric == "f1"
    assert response.plan.secondary_metric == "recall"

    mock_structured_llm.invoke.assert_called_once()


def test_empty_feedback_raises_error(
    current_plan,
    dataset_intelligence,
):
    with pytest.raises(ValueError, match="feedback"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback=" ",
            use_case="Predict customer churn",
            task_type="classification",
            dataset_intelligence=dataset_intelligence,
        )


def test_invalid_task_type_raises_error(
    current_plan,
    dataset_intelligence,
):
    with pytest.raises(ValueError, match="task type"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Change the primary metric.",
            use_case="Predict customer churn",
            task_type="clustering",
            dataset_intelligence=dataset_intelligence,
        )


def test_current_plan_task_type_mismatch(
    current_plan,
    dataset_intelligence,
):
    with pytest.raises(ValueError, match="task type mismatch"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Use F1 as the primary metric.",
            use_case="Predict house prices",
            task_type="regression",
            dataset_intelligence=dataset_intelligence,
        )


def test_empty_dataset_intelligence_raises_error(current_plan):
    with pytest.raises(ValueError, match="Dataset Intelligence"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Use F1 as the primary metric.",
            use_case="Predict customer churn",
            task_type="classification",
            dataset_intelligence={},
        )


def test_empty_use_case_raises_error(
    current_plan,
    dataset_intelligence,
):
    with pytest.raises(ValueError, match="Use case"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Use F1 as the primary metric.",
            use_case=" ",
            task_type="classification",
            dataset_intelligence=dataset_intelligence,
        )


def test_revised_plan_wrong_task_type(
    current_plan,
    dataset_intelligence,
):
    wrong_plan = ExperimentPlan(
        task_type="regression",
        candidate_models=["Linear Regression"],
        primary_metric="rmse",
        secondary_metric="mae",
        reasoning="RMSE measures the prediction error magnitude.",
    )

    wrong_response = PlannerResponse(
        status="plan_generated",
        plan=wrong_plan,
    )

    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()

    mock_llm.with_structured_output.return_value = mock_structured_llm
    mock_structured_llm.invoke.return_value = wrong_response

    with patch(
        "app.agent.experiment_planner.get_llm",
        return_value=mock_llm,
    ), pytest.raises(ValueError, match="does not match"):
        revise_experiment_plan(
            current_plan=current_plan,
            user_feedback="Change the primary metric.",
            use_case="Predict customer churn",
            task_type="classification",
            dataset_intelligence=dataset_intelligence,
        )
