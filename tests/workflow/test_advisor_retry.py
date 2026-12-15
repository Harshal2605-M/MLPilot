from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.api.v1 import experiments
from app.db.session import get_db
from app.workflow.graph import build_experiment_graph


def test_retry_route_directs_checkpoint_to_advisor_without_execution(monkeypatch):
    experiment_id = uuid4()
    run_id = uuid4()
    state = {
        "experiment_id": str(experiment_id),
        "approval_status": "approved",
        "execution_status": "completed",
        "ranking_status": "completed",
        "experiment_results": {"ranking": {"ranking": [{"run_id": str(run_id)}]}},
    }
    calls = {}

    class FakeGraph:
        def get_state(self, config):
            return SimpleNamespace(values=state)

        def invoke(self, command, config):
            calls["command"] = command
            calls["config"] = config
            return {**state, "advisor_status": "completed", "recommendation_id": str(uuid4())}

    monkeypatch.setattr(experiments.experiment_service, "get_experiment", lambda *_: object())
    request = SimpleNamespace(app=SimpleNamespace(
        state=SimpleNamespace(experiment_graph=FakeGraph())
    ))

    result = experiments.retry_experiment_advisor(experiment_id, request, object())

    assert result["advisor_status"] == "completed"
    assert isinstance(calls["command"], Command)
    assert calls["command"].goto == "advisor"
    assert calls["command"].resume is None
    assert calls["config"]["configurable"]["thread_id"] == str(experiment_id)


def test_retry_http_route_returns_advisor_status(monkeypatch):
    experiment_id = uuid4()
    state = {
        "experiment_id": str(experiment_id),
        "approval_status": "approved",
        "execution_status": "completed",
        "ranking_status": "completed",
        "experiment_results": {"ranking": {"ranking": [{"run_id": str(uuid4())}]}},
    }

    class FakeGraph:
        def get_state(self, _config):
            return SimpleNamespace(values=state)

        def invoke(self, command, config):
            assert command.goto == "advisor"
            assert config["configurable"]["thread_id"] == str(experiment_id)
            return {**state, "advisor_status": "failed", "recommendation_id": None}

    monkeypatch.setattr(experiments.experiment_service, "get_experiment", lambda *_: object())
    api = FastAPI()
    api.include_router(experiments.router, prefix="/api/v1")
    api.state.experiment_graph = FakeGraph()
    api.dependency_overrides[get_db] = lambda: iter([object()])

    with TestClient(api) as client:
        response = client.post(f"/api/v1/experiments/{experiment_id}/advisor/retry")

    assert response.status_code == 200
    assert response.json() == {
        "experiment_id": str(experiment_id),
        "advisor_status": "failed",
        "recommendation_id": None,
    }


@pytest.mark.parametrize(
    "record_status, expected_advisor_status",
    [("completed", "completed"), ("failed", "failed")],
)
def test_graph_advisor_stage_keeps_execution_and_ranking_status_independent(
    monkeypatch, record_status, expected_advisor_status
):
    experiment_id = str(uuid4())
    calls = {"advisor": 0, "training": 0}

    def advise(_state):
        calls["advisor"] += 1
        return SimpleNamespace(
            status=record_status,
            recommendation_id=uuid4(),
            error_message="Advisor failed (TimeoutError)." if record_status == "failed" else None,
        )

    def training_must_not_run(*_args, **_kwargs):
        calls["training"] += 1
        raise AssertionError("Advisor retry must not execute models.")

    monkeypatch.setattr("app.workflow.nodes.advise_from_workflow_state", advise)
    monkeypatch.setattr("app.workflow.nodes.run_baseline_experiment", training_must_not_run)
    graph = build_experiment_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": experiment_id}}
    state = {
        "experiment_id": experiment_id,
        "approval_status": "approved",
        "execution_status": "completed",
        "ranking_status": "completed",
        "experiment_results": {"ranking": {"ranking": [{"run_id": str(uuid4())}]}},
    }
    graph.update_state(config, state, as_node="advisor")

    result = graph.invoke(Command(update=state, goto="advisor"), config=config)

    assert result["advisor_status"] == expected_advisor_status
    assert result["execution_status"] == "completed"
    assert result["ranking_status"] == "completed"
    assert calls == {"advisor": 1, "training": 0}


def test_graph_skips_advisor_without_ranked_candidates(monkeypatch):
    monkeypatch.setattr(
        "app.workflow.nodes.advise_from_workflow_state",
        lambda _state: (_ for _ in ()).throw(AssertionError("LLM path must be skipped.")),
    )
    graph = build_experiment_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}}
    state = {
            "execution_status": "completed",
            "ranking_status": "completed",
            "experiment_results": {"ranking": {"ranking": []}},
    }
    graph.update_state(config, state, as_node="advisor")
    result = graph.invoke(Command(update=state, goto="advisor"), config=config)
    assert result["advisor_status"] == "skipped"


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"approval_status": "pending"}, "not approved"),
        ({"execution_status": "running"}, "not complete"),
        ({"ranking_status": "failed"}, "not complete"),
        ({"experiment_results": {"ranking": {"ranking": []}}}, "No eligible candidates"),
    ],
)
def test_retry_route_rejects_incomplete_or_empty_workflow(monkeypatch, updates, message):
    experiment_id = uuid4()
    state = {
        "experiment_id": str(experiment_id),
        "approval_status": "approved",
        "execution_status": "completed",
        "ranking_status": "completed",
        "experiment_results": {"ranking": {"ranking": [{"run_id": str(uuid4())}]}},
        **updates,
    }

    class FakeGraph:
        def get_state(self, _config):
            return SimpleNamespace(values=state)

        def invoke(self, *_args, **_kwargs):
            raise AssertionError("Invalid workflow state must not invoke the graph.")

    monkeypatch.setattr(experiments.experiment_service, "get_experiment", lambda *_: object())
    request = SimpleNamespace(app=SimpleNamespace(
        state=SimpleNamespace(experiment_graph=FakeGraph())
    ))

    with pytest.raises(HTTPException, match=message):
        experiments.retry_experiment_advisor(experiment_id, request, object())
