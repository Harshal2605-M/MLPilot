
from uuid import UUID

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000001"
)

MOCK_PLAN_ID = UUID(
    "00000000-0000-0000-0000-000000000002"
)


def mock_create_experiment_record(state):
    """Mock experiment database persistence."""
    return MOCK_EXPERIMENT_ID


def mock_save_plan_version(
    experiment_id,
    version,
    plan_data,
    created_by="llm",
    source_plan_id=None,
):
    """Mock plan-version database persistence."""
    return MOCK_PLAN_ID


def test_plan_generated_routes_to_approval(monkeypatch):
    mock_response = PlannerResponse(
        status="plan_generated",
        plan=ExperimentPlan(
            task_type="classification",
            candidate_models=["Logistic Regression"],
            primary_metric="accuracy",
            secondary_metric="f1",
            reasoning=(
                "Accuracy measures overall correctness while F1 "
                "balances precision and recall."
            ),
        ),
    )

    monkeypatch.setattr(
        "app.workflow.nodes.create_experiment_record",
        mock_create_experiment_record,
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
        "use_case": "Predict whether a customer will churn",
        "task_type": "classification",
        "dataset_intelligence": {},
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "test-experiment-001"
            }
        },
    )

    assert result["experiment_id"] == str(MOCK_EXPERIMENT_ID)
    assert result["current_plan"] is not None
    assert result["current_plan_id"] == str(MOCK_PLAN_ID)    
    assert result["plan_version"] == 1
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_started"
    assert result["clarification_question"] == ""


def test_plan_needs_clarification_routes_correctly(monkeypatch):
    mock_response = PlannerResponse(
        status="needs_clarification",
        clarification_question=(
            "What is the primary goal of this experiment?"
        ),
        plan=None,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.create_experiment_record",
        mock_create_experiment_record,
    )

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        lambda **kwargs: mock_response,
    )

    graph = build_experiment_graph()

    initial_state = {
        "use_case": "",
        "task_type": "classification",
        "dataset_intelligence": {},
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "test-experiment-002"
            }
        },
    )

    assert result["experiment_id"] == str(MOCK_EXPERIMENT_ID)
    assert result["current_plan"] is None
    assert result["clarification_question"] == (
        "What is the primary goal of this experiment?"
    )
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_started"
    assert result["plan_version"] == 0
    assert result["plan_history"] == []
