import pytest
from pydantic import ValidationError

from app.schemas.experiment_plan import ExperimentPlan


def test_valid_classification_plan():

    plan = ExperimentPlan(
        task_type="classification",
        primary_metric="recall",
        secondary_metric="precision",
        reasoning="Recall is important for identifying fraudulent transactions."
    )

    assert plan.primary_metric == "recall"


def test_valid_regression_plan():

    plan = ExperimentPlan(
        task_type="regression",
        primary_metric="mae",
        secondary_metric="rmse",
        reasoning="MAE measures the average prediction error."
    )

    assert plan.primary_metric == "mae"


def test_invalid_classification_metric():

    with pytest.raises(ValidationError):
        ExperimentPlan(
            task_type="classification",
            primary_metric="rmse",
            reasoning="RMSE is not a classification metric."
        )


def test_invalid_regression_metric():

    with pytest.raises(ValidationError):
        ExperimentPlan(
            task_type="regression",
            primary_metric="accuracy",
            reasoning="Accuracy is not a regression metric."
        )


def test_duplicate_metrics():

    with pytest.raises(ValidationError):
        ExperimentPlan(
            task_type="classification",
            primary_metric="recall",
            secondary_metric="recall",
            reasoning="Testing duplicate metric validation."
        )


def test_candidate_models_must_be_nonempty_and_unique():
    with pytest.raises(ValidationError):
        ExperimentPlan(
            task_type="classification",
            candidate_models=[],
            primary_metric="recall",
            reasoning="Recall prioritizes detection of positive examples.",
        )

    with pytest.raises(ValidationError, match="duplicates"):
        ExperimentPlan(
            task_type="classification",
            candidate_models=["Logistic Regression", "Logistic Regression"],
            primary_metric="recall",
            reasoning="Recall prioritizes detection of positive examples.",
        )


def test_candidate_models_must_match_the_task_registry():
    with pytest.raises(ValidationError, match="Unsupported candidate model"):
        ExperimentPlan(
            task_type="classification",
            candidate_models=["Linear Regression"],
            primary_metric="recall",
            reasoning="Recall prioritizes detection of positive examples.",
        )

    with pytest.raises(ValidationError, match="Unsupported candidate model"):
        ExperimentPlan(
            task_type="regression",
            candidate_models=["Logistic Regression"],
            primary_metric="mae",
            reasoning="MAE measures the mean absolute prediction error.",
        )


def test_legacy_plan_without_candidate_models_remains_readable():
    plan = ExperimentPlan(
        task_type="classification",
        primary_metric="recall",
        reasoning="Recall prioritizes detection of positive examples.",
    )
    assert plan.candidate_models is None

