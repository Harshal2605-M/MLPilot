
from unittest.mock import patch
from uuid import UUID

import pytest
from langgraph.types import Command

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000006"
)

MOCK_PLAN_ID = UUID(
    "00000000-0000-0000-0000-000000000017"
)


@pytest.fixture
def experiment_setup():
    plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning="Accuracy measures overall classification performance.",
    )

    response = PlannerResponse(
        status="plan_generated",
        plan=plan,
    )

    initial_state = {
        "experiment_id": "EXP-TERMINAL-001",
        "dataset_reference": "customer_data.csv",
        "target_column": "churn",
        "use_case": "Predict customer churn",
        "task_type": "classification",
        "dataset_intelligence": {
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
        },
    }

    return response, initial_state


def mock_save_plan_version(
    experiment_id,
    version,
    plan_data,
    created_by="llm",
    source_plan_id=None,
):
    """Mock plan-version database persistence."""
    if version != 1:
        raise ValueError(f"Unexpected plan version: {version}")

    return MOCK_PLAN_ID


@pytest.mark.parametrize(
    ("action", "expected_status"),
    [
        ("reject", "rejected"),
        ("cancel", "cancelled"),
    ],
)
def test_terminal_decisions(
    experiment_setup,
    action,
    expected_status,
):
    response, initial_state = experiment_setup

    config = {
        "configurable": {
            "thread_id": f"terminal-{action}-test",
        }
    }

    with (
        patch(
            "app.workflow.nodes.create_experiment_record",
            return_value=MOCK_EXPERIMENT_ID,
        ) as mock_create_experiment,

        patch(
            "app.workflow.nodes.save_plan_version",
            side_effect=mock_save_plan_version,
        ) as mock_save_plan,

        patch(
            "app.workflow.nodes.generate_experiment_plan",
            return_value=response,
        ),
    ):
        graph = build_experiment_graph()

        # 1. Generate plan and pause for approval.
        initial_result = graph.invoke(initial_state, config)

        assert "__interrupt__" in initial_result
        assert initial_result["approval_status"] == "pending"
        assert initial_result["current_plan_id"] == str(MOCK_PLAN_ID)

        # 2. Resume with reject or cancel.
        final_result = graph.invoke(
            Command(resume={"action": action}),
            config,
        )

        # 3. Verify terminal decision.
        assert final_result["approval_status"] == expected_status
        assert final_result["plan_version"] == 1
        assert final_result["execution_status"] == "not_started"

        # 4. Plan history must remain available.
        assert len(final_result["plan_history"]) == 1
        assert final_result["current_plan"].primary_metric == "accuracy"

        # 5. Verify persistence calls.
        mock_create_experiment.assert_called_once()
        mock_save_plan.assert_called_once()
