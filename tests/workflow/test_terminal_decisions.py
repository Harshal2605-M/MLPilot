
from unittest.mock import patch

import pytest

from app.workflow.graph import build_experiment_graph
from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from langgraph.types import Command


@pytest.fixture
def experiment_setup():
    plan = ExperimentPlan(
        task_type="classification",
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

    graph = build_experiment_graph()

    config = {
        "configurable": {
            "thread_id": f"terminal-{action}-test",
        }
    }

    with patch(
        "app.workflow.nodes.generate_experiment_plan",
        return_value=response,
    ):
        # Generate plan and pause for approval
        initial_result = graph.invoke(initial_state, config)

        assert "__interrupt__" in initial_result
        assert initial_result["approval_status"] == "pending"

        # Resume with reject or cancel
        final_result = graph.invoke(
            Command(resume={"action": action}),
            config,
        )

        assert final_result["approval_status"] == expected_status
        assert final_result["plan_version"] == 1
        assert final_result["execution_status"] == "not_started"

        # Plan history must remain available
        assert len(final_result["plan_history"]) == 1
        assert final_result["current_plan"].primary_metric == "accuracy"
