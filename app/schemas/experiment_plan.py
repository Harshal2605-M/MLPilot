from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.ml.model_registry import get_models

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

    # None is retained only so historical plan JSON/checkpoints remain readable.
    # New generated plans are required to provide a non-empty list by
    # PlannerResponse and validate_plan_node.
    candidate_models: list[str] | None = Field(default=None, min_length=1)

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

        if self.candidate_models is not None:
            if len(self.candidate_models) != len(set(self.candidate_models)):
                raise ValueError("Candidate models must not contain duplicates.")

            supported_models = get_models(self.task_type)
            unsupported_models = set(self.candidate_models) - set(supported_models)
            if unsupported_models:
                raise ValueError(
                    "Unsupported candidate model(s) for "
                    f"{self.task_type}: {sorted(unsupported_models)}"
                )

        return self
