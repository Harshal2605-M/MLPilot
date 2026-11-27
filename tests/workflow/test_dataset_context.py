
import pandas as pd
import pytest
from unittest.mock import patch

from app.workflow.dataset_context import prepare_workflow_context


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "age": [22, 25, 30, 35, 40],
        "salary": [25000, 35000, 45000, 55000, 65000],
        "churn": [0, 1, 0, 1, 0],
    })


@pytest.fixture
def mocked_preparation():
    X_train = pd.DataFrame({
        "age": [22, 25, 30, 35],
        "salary": [25000, 35000, 45000, 55000],
    })

    X_test = pd.DataFrame({
        "age": [40],
        "salary": [65000],
    })

    y_train = pd.Series([0, 1, 0, 1])
    y_test = pd.Series([0])

    intelligence = {
        "dataset_overview": {"rows": 5, "columns": 3},
        "target_analysis": {"number_of_classes": 2},
    }

    with (
        patch(
            "app.workflow.dataset_context.detect_task_type",
            return_value="classification",
        ),
        patch(
            "app.workflow.dataset_context.prepare_dataset",
            return_value=(
                X_train,
                pd.Series([0, 1, 0, 1, 0]),
                [],
            ),
        ),
        patch(
            "app.workflow.dataset_context.split_train_test",
            return_value=(X_train, X_test, y_train, y_test),
        ),
        patch(
            "app.workflow.dataset_context.analyze_numeric_features",
            return_value={"age": {"mean": 28}},
        ),
        patch(
            "app.workflow.dataset_context.analyze_categorical_features",
            return_value={},
        ),
        patch(
            "app.workflow.dataset_context.build_dataset_intelligence",
            return_value=intelligence,
        ) as mock_intelligence,
    ):
        yield mock_intelligence


def test_prepare_workflow_context_success(
    sample_dataframe,
    mocked_preparation,
):
    result = prepare_workflow_context(
        df=sample_dataframe,
        target_column="churn",
    )

    assert result["task_type"] == "classification"
    assert "dataset_intelligence" in result
    assert "numerical_analysis" in result
    assert "categorical_analysis" in result
    assert "excluded_features" in result


def test_missing_target_column_raises_error(sample_dataframe):
    with pytest.raises(ValueError, match="does not exist"):
        prepare_workflow_context(
            df=sample_dataframe,
            target_column="invalid_target",
        )


def test_uncertain_task_requires_selection(sample_dataframe):
    with patch(
        "app.workflow.dataset_context.detect_task_type",
        return_value="uncertain",
    ):
        with pytest.raises(ValueError, match="Task type is uncertain"):
            prepare_workflow_context(
                df=sample_dataframe,
                target_column="churn",
            )


def test_explicit_task_selection(
    sample_dataframe,
    mocked_preparation,
):
    with patch(
        "app.workflow.dataset_context.detect_task_type",
        return_value="uncertain",
    ):
        result = prepare_workflow_context(
            df=sample_dataframe,
            target_column="churn",
            selected_task_type="classification",
        )

    assert result["task_type"] == "classification"


def test_task_type_mismatch_raises_error(sample_dataframe):
    with patch(
        "app.workflow.dataset_context.detect_task_type",
        return_value="classification",
    ):
        with pytest.raises(ValueError, match="selected"):
            prepare_workflow_context(
                df=sample_dataframe,
                target_column="churn",
                selected_task_type="regression",
            )
