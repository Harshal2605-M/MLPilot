
from unittest.mock import patch
from uuid import UUID

from langgraph.types import Command

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000002"
)

MOCK_PLAN_V1_ID = UUID(
    "00000000-0000-0000-0000-000000000011"
)

MOCK_PLAN_V2_ID = UUID(
    "00000000-0000-0000-0000-000000000012"
)


def mock_save_plan_version(
    experiment_id,
    version,
    plan_data,
    created_by="llm",
    source_plan_id=None,
):
    """Mock database persistence with a unique ID per plan version."""
    if version == 1:
        return MOCK_PLAN_V1_ID

    if version == 2:
        return MOCK_PLAN_V2_ID

    raise ValueError(f"Unexpected plan version: {version}")


def test_complete_ai_revision_cycle():

    initial_plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning=(
            "Accuracy provides an overall measure of "
            "classification performance."
        ),
    )

    revised_plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Random Forest"],
        primary_metric="f1",
        secondary_metric="recall",
        reasoning=(
            "F1 balances precision and recall for "
            "this classification task."
        ),
    )

    initial_response = PlannerResponse(
        status="plan_generated",
        plan=initial_plan,
    )

    revised_response = PlannerResponse(
        status="plan_generated",
        plan=revised_plan,
    )

    config = {
        "configurable": {
            "thread_id": "ai-revision-test-001"
        }
    }

    initial_state = {
        "experiment_id": "EXP-001",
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
            return_value=initial_response,
        ) as mock_generate,

        patch(
            "app.workflow.nodes.revise_experiment_plan",
            return_value=revised_response,
        ) as mock_revise,

        patch(
            "app.workflow.graph.execute_experiment_node",
            return_value={
                "execution_status": "completed",
                "experiment_results": {
                    "status": "completed",
                },
            },
        ) as mock_execute,
    ):

        graph = build_experiment_graph()

        # 1. Generate Version 1
        result_v1 = graph.invoke(initial_state, config)

        assert "__interrupt__" in result_v1
        assert result_v1["plan_version"] == 1
        assert result_v1["current_plan"].primary_metric == "accuracy"
        assert result_v1["current_plan_id"] == str(MOCK_PLAN_V1_ID)
        assert result_v1["approval_status"] == "pending"

        # 2. Request AI revision
        revision_decision = {
            "action": "request_revision",
            "feedback": "Use F1 as the primary metric.",
        }

        result_v2 = graph.invoke(
            Command(resume=revision_decision),
            config,
        )

        # 3. Verify revised plan
        assert "__interrupt__" in result_v2
        assert result_v2["plan_version"] == 2
        assert result_v2["current_plan"].primary_metric == "f1"
        assert result_v2["current_plan"].secondary_metric == "recall"
        assert result_v2["current_plan_id"] == str(MOCK_PLAN_V2_ID)
        assert result_v2["approval_status"] == "pending"

        assert len(result_v2["plan_history"]) == 2

        assert (
            result_v2["plan_history"][0]["primary_metric"]
            == "accuracy"
        )

        assert (
            result_v2["plan_history"][1]["primary_metric"]
            == "f1"
        )

        # 4. Approve Version 2
        final_result = graph.invoke(
            Command(resume={"action": "approve"}),
            config,
        )

        # 5. Verify execution
        assert final_result["approval_status"] == "approved"
        assert final_result["plan_version"] == 2
        assert final_result["execution_status"] == "completed"

        mock_create_experiment.assert_called_once()
        assert mock_save_plan.call_count == 2
        mock_generate.assert_called_once()
        mock_revise.assert_called_once()
        mock_execute.assert_called_once()
