from typing import Literal

from pydantic import BaseModel, model_validator

from app.schemas.experiment_plan import ExperimentPlan


class PlannerResponse(BaseModel):

    status: Literal["needs_clarification", "plan_generated"]

    clarification_question: str | None = None

    plan: ExperimentPlan | None = None


    @model_validator(mode="after")
    def validate_response(self):

        if self.status == "needs_clarification":

            if not self.clarification_question:
                raise ValueError(
                    "Clarification question is required."
                )

            if self.plan is not None:
                raise ValueError(
                    "Plan must be None when clarification is needed."
                )

        elif self.status == "plan_generated":

            if self.plan is None:
                raise ValueError(
                    "Experiment plan is required."
                )

            if self.clarification_question is not None:
                raise ValueError(
                    "Clarification question must be None when plan is generated."
                )

            if not self.plan.candidate_models:
                raise ValueError(
                    "Generated plans must include candidate models."
                )

        return self
