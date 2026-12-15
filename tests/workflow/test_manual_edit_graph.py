
from unittest.mock import patch
from uuid import UUID

from langgraph.types import Command

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000005"
)

MOCK_PLAN_V1_ID = UUID(
    "00000000-0000-0000-0000-000000000015"
)

MOCK_PLAN_V2_ID = UUID(
    "00000000-0000-0000-0000-000000000016"
)


def mock_save_plan_version(
    experiment_id,
    version,
    plan_data,
    created_by="llm",
    source_plan_id=None,
):
    """Mock plan-version persistence with unique IDs."""
    if version == 1:
        return MOCK_PLAN_V1_ID

    if version == 2:
        return MOCK_PLAN_V2_ID

    raise ValueError(f"Unexpected plan version: {version}")


def test_complete_manual_edit_cycle():

    initial_plan = ExperimentPlan(
        task_type="classification",
        candidate_models=["Logistic Regression"],
        primary_metric="accuracy",
        secondary_metric="f1",
        reasoning=(
            "Accuracy measures overall classification performance."
        ),
    )

    initial_response = PlannerResponse(
        status="plan_generated",
        plan=initial_plan,
    )

    config = {
        "configurable": {
            "thread_id": "manual-edit-test-001"
        }
    }

    initial_state = {
        "experiment_id": "EXP-MANUAL-001",
        "dataset_reference": "b0528858-79ec-4a12-875b-38e82feb65a7",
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
            "app.workflow.graph.execute_experiment_node",
            return_value={
                "execution_status": "completed",
                "experiment_results": {
                    "status": "completed",
                },
            },
        ) as mock_execute,
    ):

        # Build graph after applying mocks.
        graph = build_experiment_graph()

        # 1. Generate initial plan.
        result_v1 = graph.invoke(initial_state, config)

        assert "__interrupt__" in result_v1
        assert result_v1["plan_version"] == 1
        assert result_v1["current_plan"].primary_metric == "accuracy"
        assert result_v1["current_plan_id"] == str(MOCK_PLAN_V1_ID)

        # 2. Request manual editing.
        manual_decision = {
            "action": "manual_edit",
            "edits": {
                "primary_metric": "recall",
            },
        }

        result_v2 = graph.invoke(
            Command(resume=manual_decision),
            config,
        )

        # 3. Verify revised plan.
        assert "__interrupt__" in result_v2
        assert result_v2["plan_version"] == 2
        assert result_v2["current_plan"].primary_metric == "recall"
        assert result_v2["current_plan_id"] == str(MOCK_PLAN_V2_ID)
        assert result_v2["approval_status"] == "pending"

        # 4. Verify plan history.
        assert len(result_v2["plan_history"]) == 2

        assert result_v2["plan_history"][0]["primary_metric"] == "accuracy"
        assert result_v2["plan_history"][1]["primary_metric"] == "recall"

        # 5. Approve edited plan.
        final_result = graph.invoke(
            Command(resume={"action": "approve"}),
            config,
        )

        # 6. Verify execution.
        assert final_result["approval_status"] == "approved"
        assert final_result["plan_version"] == 2
        assert final_result["execution_status"] == "completed"

        assert (
            final_result["experiment_results"]["status"]
            == "completed"
        )

        mock_create_experiment.assert_called_once()
        assert mock_save_plan.call_count == 2
        mock_generate.assert_called_once()
        mock_execute.assert_called_once()

        # Verify the manual edit is persisted as a user-created version.
        second_save_call = mock_save_plan.call_args_list[1]
        assert second_save_call.kwargs["created_by"] == "user"
