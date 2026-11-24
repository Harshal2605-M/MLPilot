from app.workflow.graph import build_experiment_graph
from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse


def test_plan_generated_routes_to_approval(monkeypatch):

    mock_response = PlannerResponse(
        status="plan_generated",
        plan=ExperimentPlan(
            task_type="classification",
            primary_metric="accuracy",
            secondary_metric="f1",
            reasoning="Accuracy measures overall correctness while F1 balances precision and recall.",
        ),
    )

    def mock_generate_plan(**kwargs):
        return mock_response

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        mock_generate_plan,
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

    assert result["current_plan"] is not None
    assert result["plan_version"] == 1
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_started"
    assert result["clarification_question"] == ""

def test_plan_needs_clarification_routes_correctly(monkeypatch):

    mock_response = PlannerResponse(
        status="needs_clarification",
        clarification_question="What is the primary goal of this experiment?",
        plan=None,
    )

    def mock_generate_plan(**kwargs):
        return mock_response

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        mock_generate_plan,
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

    assert result["current_plan"] is None
    assert result["clarification_question"] == "What is the primary goal of this experiment?"
    assert result["approval_status"] == "pending"
    assert result["execution_status"] == "not_started"
    assert result["plan_version"] == 0
    assert result["plan_history"] == []