
from unittest.mock import patch
from uuid import UUID

from langgraph.types import Command

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000004"
)

MOCK_PLAN_ID = UUID(
    "00000000-0000-0000-0000-000000000014"
)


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


def test_graph_pauses_for_human_approval(monkeypatch):

    mock_response = PlannerResponse(
        status="plan_generated",
        plan=ExperimentPlan(
            task_type="classification",
            candidate_models=["Logistic Regression"],
            primary_metric="accuracy",
            secondary_metric="f1",
            reasoning=(
                "Accuracy measures overall correctness, "
                "while F1 balances precision and recall."
            ),
        ),
    )

    monkeypatch.setattr(
        "app.workflow.nodes.create_experiment_record",
        lambda state: MOCK_EXPERIMENT_ID,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.save_plan_version",
        mock_save_plan_version,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        lambda **kwargs: mock_response,
    )

    graph = build_experiment_graph()

    initial_state = {
        "experiment_id": "test-experiment-001",
        "use_case": "Predict customer churn",
        "task_type": "classification",
        "dataset_intelligence": {},
    }

    config = {
        "configurable": {
            "thread_id": "test-experiment-001"
        }
    }

    result = graph.invoke(initial_state, config=config)

    # Verify that execution paused at human approval.
    assert "__interrupt__" in result

    assert result["current_plan_id"] == str(MOCK_PLAN_ID)

    interrupt_data = result["__interrupt__"][0].value

    # Verify interrupt payload.
    assert interrupt_data["message"] == (
        "Please review the experiment plan and choose an action."
    )

    assert interrupt_data["plan_version"] == 1

    assert interrupt_data["available_actions"] == [
        "approve",
        "request_revision",
        "manual_edit",
        "reject",
        "cancel",
    ]

    assert (
        interrupt_data["experiment_plan"]["primary_metric"]
        == "accuracy"
    )


def test_graph_resumes_after_human_decision(monkeypatch):

    mock_response = PlannerResponse(
        status="plan_generated",
        plan=ExperimentPlan(
            task_type="classification",
            candidate_models=["Logistic Regression"],
            primary_metric="accuracy",
            secondary_metric="f1",
            reasoning=(
                "Accuracy measures overall correctness, "
                "while F1 balances precision and recall."
            ),
        ),
    )

    monkeypatch.setattr(
        "app.workflow.nodes.create_experiment_record",
        lambda state: MOCK_EXPERIMENT_ID,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.save_plan_version",
        mock_save_plan_version,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        lambda **kwargs: mock_response,
    )

    initial_state = {
        "experiment_id": "test-experiment-002",
        "dataset_reference": "b0528858-79ec-4a12-875b-38e82feb65a7",
        "target_column": "churn",
        "use_case": "Predict customer churn",
        "task_type": "classification",
        "dataset_intelligence": {},
    }

    config = {
        "configurable": {
            "thread_id": "test-experiment-002"
        }
    }

    with patch(
        "app.workflow.graph.execute_experiment_node",
        return_value={
            "execution_status": "completed",
            "experiment_results": {
                "status": "completed",
            },
        },
    ) as mock_execute:

        graph = build_experiment_graph()

        # 1. First invocation: workflow pauses.
        paused_result = graph.invoke(
            initial_state,
            config=config,
        )

        assert "__interrupt__" in paused_result
        assert paused_result["approval_status"] == "pending"
        assert paused_result["execution_status"] == "not_started"
        assert paused_result["current_plan_id"] == str(MOCK_PLAN_ID)

        # 2. Human approves the plan.
        decision = {
            "action": "approve",
            "feedback": "The experiment plan looks good.",
        }

        # 3. Resume the workflow.
        resumed_result = graph.invoke(
            Command(resume=decision),
            config=config,
        )

        # 4. Verify approval and execution.
        assert resumed_result["user_feedback"] == decision
        assert resumed_result["approval_status"] == "approved"
        assert resumed_result["execution_status"] == "completed"

        assert (
            resumed_result["experiment_results"]["status"]
            == "completed"
        )

        mock_execute.assert_called_once()
