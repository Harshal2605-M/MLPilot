import pytest
from unittest.mock import patch

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.agent.experiment_planner import validate_planner_inputs, build_planner_prompt, generate_experiment_plan


def test_valid_planner_inputs():

    valid, message = validate_planner_inputs(
        use_case="Fraud detection",
        task_type="classification",
        dataset_intelligence={"target_analysis": {}},
    )

    assert valid is True
    assert message is None


def test_missing_use_case():

    valid, message = validate_planner_inputs(
        use_case=None,
        task_type="classification",
        dataset_intelligence={"target_analysis": {}},
    )

    assert valid is False
    assert message is not None


def test_blank_use_case():

    valid, message = validate_planner_inputs(
        use_case="   ",
        task_type="classification",
        dataset_intelligence={"target_analysis": {}},
    )

    assert valid is False
    assert message is not None


def test_invalid_task_type():

    with pytest.raises(ValueError):
        validate_planner_inputs(
            use_case="Fraud detection",
            task_type="unknown",
            dataset_intelligence={"target_analysis": {}},
        )


def test_empty_dataset_intelligence():

    with pytest.raises(ValueError):
        validate_planner_inputs(
            use_case="Fraud detection",
            task_type="classification",
            dataset_intelligence={},
        )


def test_classification_prompt():

    prompt = build_planner_prompt(
        use_case="Fraud detection",
        task_type="classification",
        dataset_intelligence={
            "target_analysis": {
                "imbalance_ratio": 5.2
            }
        },
    )

    assert "Fraud detection" in prompt
    assert "classification" in prompt
    assert "accuracy" in prompt
    assert "recall" in prompt
    assert "5.2" in prompt


def test_regression_prompt():

    prompt = build_planner_prompt(
        use_case="House price prediction",
        task_type="regression",
        dataset_intelligence={
            "target_analysis": {
                "skewness": 1.5
            }
        },
    )

    assert "House price prediction" in prompt
    assert "regression" in prompt
    assert "rmse" in prompt
    assert "mae" in prompt



def test_missing_use_case_returns_clarification():

    with patch("app.agent.experiment_planner.get_llm") as mock_llm:

        response = generate_experiment_plan(
            use_case=None,
            task_type="classification",
            dataset_intelligence={"target_analysis": {}},
        )

        assert isinstance(response, PlannerResponse)
        assert response.status == "needs_clarification"
        assert response.plan is None
        mock_llm.assert_not_called()


def test_classification_experiment_plan():

    response = generate_experiment_plan(
        use_case="Detect fraudulent transactions. Missing fraud cases are costly.",
        task_type="classification",
        dataset_intelligence={
            "target_analysis": {
                "number_of_classes": 2,
                "imbalance_ratio": 5.2,
            }
        },
    )

    assert response.status == "plan_generated"
    assert isinstance(response.plan, ExperimentPlan)
    assert response.plan.task_type == "classification"


def test_regression_experiment_plan():

    response = generate_experiment_plan(
        use_case="Predict house prices. Large prediction errors are costly.",
        task_type="regression",
        dataset_intelligence={
            "target_analysis": {
                "mean": 2500000,
                "median": 2200000,
                "skewness": 1.5,
            }
        },
    )

    assert response.status == "plan_generated"
    assert response.plan.task_type == "regression"


def test_unclear_use_case_requests_clarification():

    response = generate_experiment_plan(
        use_case="I want to build a model.",
        task_type="classification",
        dataset_intelligence={
            "target_analysis": {
                "number_of_classes": 2,
            }
        },
    )

    assert response.status == "needs_clarification"
    assert response.clarification_question
    assert response.plan is None