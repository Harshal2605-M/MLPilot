from typing import Literal

from pydantic import BaseModel, Field, model_validator


ClassificationMetric = Literal[
    "accuracy",
    "precision",
    "recall",
    "f1",
]

RegressionMetric = Literal[
    "r2",
    "mae",
    "mse",
    "rmse",
]


class ExperimentPlan(BaseModel):

    task_type: Literal["classification", "regression"]

    primary_metric: ClassificationMetric | RegressionMetric

    secondary_metric: ClassificationMetric | RegressionMetric | None = None

    reasoning: str = Field(
        min_length=10,
        description="Evidence-based explanation for the selected metrics."
    )

    @model_validator(mode="after")
    def validate_metrics(self):

        classification_metrics = {
            "accuracy", "precision", "recall", "f1"
        }

        regression_metrics = {
            "r2", "mae", "mse", "rmse"
        }

        allowed_metrics = (
            classification_metrics
            if self.task_type == "classification"
            else regression_metrics
        )

        if self.primary_metric not in allowed_metrics:
            raise ValueError(
                f"Invalid primary metric for {self.task_type}"
            )

        if self.secondary_metric is not None:

            if self.secondary_metric not in allowed_metrics:
                raise ValueError(
                    f"Invalid secondary metric for {self.task_type}"
                )

            if self.primary_metric == self.secondary_metric:
                raise ValueError(
                    "Primary and secondary metrics must be different"
                )

        return self