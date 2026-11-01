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

