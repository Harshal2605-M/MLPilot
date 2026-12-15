from datetime import UTC, datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.repositories import execution_repository, recommendation_repository
from app.schemas.experiment_dashboard import ExperimentDashboardResponse
from app.schemas.model_comparison import ExperimentComparisonResponse
from app.services import execution_service
from app.services import dashboard_service
from app.services import experiment_service
from app.services import recommendation_service


@pytest.fixture
def client(monkeypatch):
    app.dependency_overrides[get_db] = lambda: iter([object()])
    yield TestClient(app)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def experiment_item():
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        experiment_id=uuid4(), name="Example", dataset_filename="data.csv",
        target_column="label", task_type="classification", status="completed",
        approval_status="approved", execution_status="completed",
        current_plan_version=1, created_at=now, updated_at=now,
        started_at=now, completed_at=now,
        dataset_reference="private/path", dataset_hash="secret",
        execution_config={"private": True},
    )


def stub_service(monkeypatch, items, total=1):
    calls = {}

    def list_experiments(db, **kwargs):
        calls["list"] = kwargs
        return items

    def count_experiments(db, **kwargs):
        calls["count"] = kwargs
        return total

    monkeypatch.setattr(experiment_service, "list_experiments", list_experiments)
    monkeypatch.setattr(experiment_service, "count_experiments", count_experiments)
    return calls


def test_paginated_response_exposes_only_public_fields(client, monkeypatch, experiment_item):
    stub_service(monkeypatch, [experiment_item])
    response = client.get("/api/v1/experiments?limit=1&offset=2")

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (1, 1, 2)
    assert len(body["items"]) == 1
    assert set(body["items"][0]) == {
        "experiment_id", "name", "dataset_filename", "target_column", "task_type",
        "status", "approval_status", "execution_status", "current_plan_version",
        "created_at", "updated_at", "started_at", "completed_at",
    }
    assert "dataset_reference" not in body["items"][0]
    assert "dataset_hash" not in body["items"][0]
    assert "execution_config" not in body["items"][0]


def test_empty_experiment_history(client, monkeypatch):
    stub_service(monkeypatch, [], total=0)
    response = client.get("/api/v1/experiments")
    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0, "limit": 20, "offset": 0}


@pytest.mark.parametrize("filters", [
    {"status": "completed"},
    {"task_type": "classification"},
    {"approval_status": "approved"},
    {"execution_status": "completed"},
])
def test_filters_are_passed_to_service(client, monkeypatch, filters):
    calls = stub_service(monkeypatch, [], total=0)
    response = client.get("/api/v1/experiments", params=filters)
    assert response.status_code == 200
    expected_filters = {
        "status": filters.get("status"),
        "task_type": filters.get("task_type"),
        "approval_status": filters.get("approval_status"),
        "execution_status": filters.get("execution_status"),
    }
    assert calls["list"] == {"limit": 20, "offset": 0, **expected_filters}
    assert calls["count"] == expected_filters


@pytest.mark.parametrize("params", [
    {"limit": 0}, {"limit": 101}, {"offset": -1},
])
def test_invalid_pagination_parameters_return_422(client, params):
    assert client.get("/api/v1/experiments", params=params).status_code == 422


def test_plan_history_returns_persisted_versions_in_service_order(client, monkeypatch):
    experiment_id = uuid4()
    first_id, second_id = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    experiment = SimpleNamespace(
        experiment_id=experiment_id, current_plan_version=2,
    )
    plans = [
        SimpleNamespace(
            plan_id=first_id, experiment_id=experiment_id, version=1,
            plan_data={"models": ["one"]}, created_by="llm",
            source_plan_id=None, created_at=now,
        ),
        SimpleNamespace(
            plan_id=second_id, experiment_id=experiment_id, version=2,
            plan_data={"models": ["two"]}, created_by="user",
            source_plan_id=first_id, created_at=now,
        ),
    ]
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: experiment)
    monkeypatch.setattr(experiment_service, "list_experiment_plans", lambda *_: plans)

    response = client.get(f"/api/v1/experiments/{experiment_id}/plans")
    assert response.status_code == 200
    body = response.json()
    assert body["current_plan_version"] == 2
    assert [plan["version"] for plan in body["items"]] == [1, 2]
    assert body["items"][1]["source_plan_id"] == str(first_id)


def test_plan_history_empty_and_unknown_experiment(client, monkeypatch):
    experiment_id = uuid4()
    experiment = SimpleNamespace(experiment_id=experiment_id, current_plan_version=None)
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: experiment)
    monkeypatch.setattr(experiment_service, "list_experiment_plans", lambda *_: [])
    assert client.get(f"/api/v1/experiments/{experiment_id}/plans").json()["items"] == []

    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: None)
    assert client.get(f"/api/v1/experiments/{experiment_id}/plans").status_code == 404


def test_run_history_pagination_and_filters(client, monkeypatch):
    experiment_id = uuid4()
    run = SimpleNamespace(
        run_id=uuid4(), experiment_id=experiment_id, plan_id=uuid4(),
        parent_run_id=None, run_type="candidate", training_scope="holdout",
        model_name="Model", model_key="model_key", status="failed",
        started_at=None, completed_at=None, created_at=datetime.now(timezone.utc),
        error_code="training_error", error_message="failed",
        model_config={"secret": True}, preprocessing_config={"secret": True},
    )
    monkeypatch.setattr(
        experiment_service, "get_experiment",
        lambda *_: SimpleNamespace(experiment_id=experiment_id),
    )
    calls = {}

    def list_runs(db, exp_id, **kwargs):
        calls["list"] = (exp_id, kwargs)
        return [run]

    def count_runs(db, exp_id, **kwargs):
        calls["count"] = (exp_id, kwargs)
        return 3
    monkeypatch.setattr(execution_service, "list_experiment_runs", list_runs)
    monkeypatch.setattr(execution_service, "count_experiment_runs", count_runs)

    response = client.get(
        f"/api/v1/experiments/{experiment_id}/runs",
        params={"limit": 1, "offset": 2, "status": "failed", "run_type": "candidate"},
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (3, 1, 2)
    assert body["items"][0]["run_type"] == "candidate"
    assert "model_config" not in body["items"][0]
    assert calls["list"][1] == {
        "limit": 1, "offset": 2, "status": "failed", "run_type": "candidate",
        "training_scope": None, "model_key": None,
    }
    assert calls["count"][1] == {
        "status": "failed", "run_type": "candidate",
        "training_scope": None, "model_key": None,
    }


def test_run_history_empty_and_unknown_experiment(client, monkeypatch):
    experiment_id = uuid4()
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: None)
    assert client.get(f"/api/v1/experiments/{experiment_id}/runs").status_code == 404

    monkeypatch.setattr(
        experiment_service, "get_experiment",
        lambda *_: SimpleNamespace(experiment_id=experiment_id),
    )
    monkeypatch.setattr(execution_service, "list_experiment_runs", lambda *a, **k: [])
    monkeypatch.setattr(execution_service, "count_experiment_runs", lambda *a, **k: 0)
    response = client.get(f"/api/v1/experiments/{experiment_id}/runs")
    assert response.status_code == 200
    assert response.json()["items"] == []


def test_comparison_uses_candidate_metrics_and_persisted_rank(monkeypatch):
    experiment_id = uuid4()
    run_id, final_run_id = uuid4(), uuid4()
    run = SimpleNamespace(
        run_id=run_id, plan_id=uuid4(), model_name="Candidate",
        model_key="candidate", status="failed", run_type="candidate",
        training_scope="holdout", error_code="error", error_message="failed",
    )
    metric = SimpleNamespace(
        run_id=run_id, metric_name="accuracy", metric_value=0.8,
        metric_scope="test", metric_details={"class": {"A": 0.9}},
    )
    recommendation_id = uuid4()
    recommendation = SimpleNamespace(
        recommendation_id=recommendation_id, plan_id=run.plan_id, status="completed",
        recommended_run_id=run_id, reasoning_summary="Tradeoffs", created_at=datetime.now(timezone.utc),
    )
    candidate = SimpleNamespace(
        run_id=run_id, rank_position=1, metric_snapshot={"accuracy": 0.8},
        llm_explanation="Good balance",
    )
    monkeypatch.setattr(execution_repository, "list_candidate_runs", lambda *_: [run])
    monkeypatch.setattr(execution_repository, "get_metrics_by_runs", lambda *_: [metric])
    monkeypatch.setattr(
        recommendation_repository, "list_recommendations_by_experiment",
        lambda *_args, **_kwargs: [recommendation],
    )
    monkeypatch.setattr(
        recommendation_repository, "get_candidates_by_recommendation",
        lambda *_: [candidate],
    )

    comparison = execution_service.build_experiment_comparison(
        object(), SimpleNamespace(
            experiment_id=experiment_id, name="Example", task_type="classification",
            target_column="label",
        ),
    )
    validated = ExperimentComparisonResponse.model_validate(comparison)
    assert final_run_id not in [item["run_id"] for item in comparison["models"]]
    assert validated.models[0].metrics[0].metric_scope == "test"
    assert validated.models[0].metrics[0].metric_details["class"]["A"] == 0.9
    assert comparison["models"][0]["failure_information"]["error_code"] == "error"
    assert comparison["models"][0]["rank_position"] == 1
    assert comparison["recommendation"]["candidates"][0].rank_position == 1


def test_comparison_empty_state_and_no_recommendation(monkeypatch):
    monkeypatch.setattr(execution_repository, "list_candidate_runs", lambda *_: [])
    monkeypatch.setattr(
        recommendation_repository, "list_recommendations_by_experiment",
        lambda *_args, **_kwargs: [],
    )
    result = execution_service.build_experiment_comparison(
        object(), SimpleNamespace(
            experiment_id=uuid4(), name=None, task_type="classification",
            target_column="label",
        ),
    )
    assert result["comparison_status"] == "no_runs"
    assert result["models"] == []
    assert result["recommendation"] is None


def test_recommendation_history_and_details(client, monkeypatch):
    experiment_id, recommendation_id, run_id = uuid4(), uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    recommendation = SimpleNamespace(
        recommendation_id=recommendation_id, experiment_id=experiment_id,
        plan_id=uuid4(), status="completed", provider="provider", llm_model="model",
        recommended_run_id=run_id, reasoning_summary="reason", created_at=now,
        completed_at=now, response_payload={"choice": "model"},
        input_snapshot={"private_prompt": "omit"},
    )
    candidate = SimpleNamespace(
        candidate_id=uuid4(), run_id=run_id, rank_position=1,
        metric_snapshot={"accuracy": 0.9}, llm_explanation="Explanation", created_at=now,
    )
    recommended_model = SimpleNamespace(
        run_id=run_id, model_name="Candidate", model_key="candidate", status="succeeded",
        model_config={"secret": True},
    )
    monkeypatch.setattr(
        experiment_service, "get_experiment",
        lambda *_: SimpleNamespace(experiment_id=experiment_id),
    )
    monkeypatch.setattr(recommendation_service, "list_experiment_recommendations", lambda *a, **k: [recommendation])
    monkeypatch.setattr(recommendation_service, "count_experiment_recommendations", lambda *_: 1)
    history = client.get(f"/api/v1/experiments/{experiment_id}/recommendations")
    assert history.status_code == 200
    assert history.json()["items"][0]["reasoning_summary"] == "reason"
    assert "input_snapshot" not in history.json()["items"][0]

    monkeypatch.setattr(
        recommendation_service, "get_recommendation_details",
        lambda *_: (recommendation, recommended_model, [candidate]),
    )
    detail = client.get(f"/api/v1/recommendations/{recommendation_id}")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["candidates"][0]["rank_position"] == 1
    assert detail_body["recommended_model"]["model_name"] == "Candidate"
    assert "input_snapshot" not in detail_body
    assert "model_config" not in detail_body["recommended_model"]


def test_failed_recommendation_detail_allows_no_recommended_model(client, monkeypatch):
    experiment_id, recommendation_id = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    recommendation = SimpleNamespace(
        recommendation_id=recommendation_id,
        experiment_id=experiment_id,
        plan_id=uuid4(),
        status="failed",
        provider="groq",
        llm_model="configured-model",
        recommended_run_id=None,
        reasoning_summary=None,
        created_at=now,
        completed_at=now,
        response_payload=None,
        error_message="Advisor failed (TimeoutError).",
    )
    monkeypatch.setattr(
        recommendation_service,
        "get_recommendation_details",
        lambda *_: (recommendation, None, []),
    )

    response = client.get(f"/api/v1/recommendations/{recommendation_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["recommended_run_id"] is None
    assert response.json()["recommended_model"] is None


def test_recommendation_detail_exposes_only_validated_advisor_evidence(client, monkeypatch):
    experiment_id, recommendation_id = uuid4(), uuid4()
    plan_id, run_id, metric_id = uuid4(), uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    evidence_snapshot = {
        "schema_version": 1,
        "experiment_id": str(experiment_id),
        "plan_id": str(plan_id),
        "plan_version": 1,
        "task_type": "classification",
        "target_column": "label",
        "business_use_case": "Predict the label",
        "prediction_objective": "Predict the label",
        "approved_candidate_models": ["Logistic Regression"],
        "primary_metric": "accuracy",
        "secondary_metric": None,
        "primary_metric_direction": "maximize",
        "secondary_metric_direction": None,
        "dataset_profile": {"dataset_overview": {"rows": 20}},
        "candidates": [{
            "run_id": str(run_id),
            "model_id": "Logistic Regression",
            "model_name": "Logistic Regression",
            "experiment_id": str(experiment_id),
            "plan_id": str(plan_id),
            "status": "completed",
            "rank_position": 1,
            "primary_metric_name": "accuracy",
            "primary_metric_value": 0.9,
            "secondary_metric_name": None,
            "secondary_metric_value": None,
            "evaluation_metrics": [{
                "metric_id": str(metric_id),
                "metric_name": "accuracy",
                "metric_value": 0.9,
                "metric_scope": "test",
                "metric_details": None,
            }],
            "evidence_references": [f"{metric_id}#/metric_value"],
        }],
        "evidence_hash": "internal-fingerprint",
        "prompt_version": "m5.8.4-v1",
        "output_schema_version": 1,
    }
    recommendation = SimpleNamespace(
        recommendation_id=recommendation_id,
        experiment_id=experiment_id,
        plan_id=plan_id,
        status="failed",
        provider="groq",
        llm_model="configured-model",
        recommended_run_id=None,
        reasoning_summary=None,
        created_at=now,
        completed_at=now,
        response_payload=None,
        input_snapshot=evidence_snapshot,
        error_message="Advisor failed (TimeoutError).",
        prompt_version="m5.8.4-v1",
        output_schema_version=1,
    )
    monkeypatch.setattr(
        recommendation_service,
        "get_recommendation_details",
        lambda *_: (recommendation, None, []),
    )

    response = client.get(f"/api/v1/recommendations/{recommendation_id}")

    assert response.status_code == 200
    detail = response.json()
    assert detail["evidence_snapshot"]["candidates"][0]["run_id"] == str(run_id)
    assert "evidence_hash" not in detail["evidence_snapshot"]
    assert detail["advisor_error"] == "Advisor failed (TimeoutError)."


def test_selection_read_and_submit(client, monkeypatch):
    experiment_id, run_id = uuid4(), uuid4()
    selection = SimpleNamespace(
        selection_id=uuid4(), experiment_id=experiment_id, recommendation_id=None,
        selected_run_id=run_id, selection_source="user", selection_note="chosen",
        selected_at=datetime.now(UTC), is_current=True,
        decision_type="selected_without_recommendation", revision_of_selection_id=None,
    )
    monkeypatch.setattr(
        experiment_service, "get_experiment",
        lambda *_: SimpleNamespace(experiment_id=experiment_id),
    )
    monkeypatch.setattr(recommendation_service, "get_current_model_selection", lambda *_: selection)
    assert client.get(f"/api/v1/experiments/{experiment_id}/selection").json()["selected_run_id"] == str(run_id)

    monkeypatch.setattr(recommendation_service, "list_model_selections", lambda *a, **k: [selection])
    monkeypatch.setattr(recommendation_service, "count_model_selections", lambda *_: 1)
    assert client.get(f"/api/v1/experiments/{experiment_id}/selections").json()["total"] == 1

    calls = {}
    def save_selection(db, data, _state):
        calls.update(data)
        return selection
    monkeypatch.setattr(recommendation_service, "select_model", save_selection)
    class FakeGraph:
        def get_state(self, _config):
            return SimpleNamespace(values={"experiment_id": str(experiment_id)}, next=("await_model_selection",))
        def invoke(self, _command, config):
            assert config["configurable"]["thread_id"] == str(experiment_id)
            return {}
    monkeypatch.setattr(app.state, "experiment_graph", FakeGraph(), raising=False)
    run = SimpleNamespace(run_id=run_id, plan_id=uuid4(), model_key="model", model_name="Model",
                          model_config={}, preprocessing_config={})
    monkeypatch.setattr(execution_repository, "get_run_by_id", lambda *_: run)
    monkeypatch.setattr(experiment_service, "list_experiment_plans", lambda *_: [SimpleNamespace(plan_id=run.plan_id, version=1)])
    response = client.post(
        f"/api/v1/experiments/{experiment_id}/selection",
        json={"selected_run_id": str(run_id), "selection_source": "user", "selection_note": "chosen",
              "idempotency_key": str(uuid4())},
    )
    assert response.status_code == 201, response.text
    assert calls["experiment_id"] == experiment_id


def test_cross_experiment_run_selection_rejected(monkeypatch):
    experiment_id = uuid4()
    foreign_run = SimpleNamespace(experiment_id=uuid4())
    monkeypatch.setattr(execution_repository, "get_run_by_id", lambda *_: foreign_run)
    db = SimpleNamespace(rollback=lambda: None)
    with pytest.raises(ValueError, match="does not belong"):
        recommendation_service.select_model(db, {
            "experiment_id": experiment_id,
            "selected_run_id": uuid4(),
            "selection_source": "user",
        })


def test_selection_rejected_when_workflow_has_no_eligible_candidates(client, monkeypatch):
    experiment_id = uuid4()
    monkeypatch.setattr(
        experiment_service, "get_experiment",
        lambda *_: SimpleNamespace(experiment_id=experiment_id),
    )

    class Graph:
        def get_state(self, _config):
            return SimpleNamespace(
                values={
                    "experiment_id": str(experiment_id),
                    "selection_status": "selection_unavailable",
                },
                next=(),
            )

    monkeypatch.setattr(app.state, "experiment_graph", Graph(), raising=False)
    response = client.post(
        f"/api/v1/experiments/{experiment_id}/selection",
        json={
            "selected_run_id": str(uuid4()),
            "selection_source": "user",
            "idempotency_key": str(uuid4()),
        },
    )
    assert response.status_code == 409
    assert "no eligible candidates" in response.json()["detail"]


def test_dashboard_aggregates_persisted_data_without_exposing_artifact_path(monkeypatch):
    experiment_id, run_id = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    experiment = SimpleNamespace(
        experiment_id=experiment_id, name="Example", dataset_filename="data.csv",
        target_column="label", task_type="classification", use_case="review",
        status="completed", approval_status="approved", execution_status="completed",
        current_plan_version=1, created_at=now, completed_at=now,
        dataset_profile={"dataset_overview": {
            "rows": 10, "columns": 3, "numerical_columns": ["age"],
            "categorical_columns": ["label"], "missing_values": {"age": 1},
        }, "numerical_features": {"descriptive_statistics": {"age": {"mean": 4}}}},
    )
    final_run = SimpleNamespace(
        run_id=uuid4(), status="completed", model_name="Selected", model_key="selected",
        started_at=now, completed_at=now, error_code=None, error_message=None,
    )
    recommendation = SimpleNamespace(
        recommendation_id=uuid4(), status="completed", recommended_run_id=run_id,
        reasoning_summary="Reasoning",
    )
    candidates = [SimpleNamespace(
        candidate_id=uuid4(), run_id=uuid4(), rank_position=index,
        metric_snapshot={"score": index}, llm_explanation="why", created_at=now,
    ) for index in range(1, 5)]
    selection = SimpleNamespace(
        selection_id=uuid4(), experiment_id=experiment_id, recommendation_id=None,
        selected_run_id=run_id, selection_source="user", selection_note=None,
        selected_at=now, is_current=True,
    )
    artifact = SimpleNamespace(
        artifact_id=uuid4(), final_run_id=final_run.run_id,
        selection_id=selection.selection_id, artifact_type="model", file_name="model.pkl",
        file_format="pkl", size_bytes=100, checksum_sha256="abc", status="verified",
        created_at=now, storage_uri="private/path",
    )
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: experiment)
    monkeypatch.setattr(experiment_service, "list_experiment_plans", lambda *_: [])
    monkeypatch.setattr(execution_repository, "summarize_runs_by_experiment", lambda *_: [
        ("candidate", "succeeded", 2), ("candidate", "failed", 1),
        ("final_training", "completed", 1),
    ])
    monkeypatch.setattr(execution_service, "build_experiment_comparison", lambda *_: {"models": []})
    monkeypatch.setattr(execution_repository, "get_latest_final_run", lambda *_: final_run)
    monkeypatch.setattr(recommendation_repository, "list_recommendations_by_experiment", lambda *a, **k: [recommendation])
    monkeypatch.setattr(recommendation_repository, "get_candidates_by_recommendation", lambda *_: candidates)
    monkeypatch.setattr(execution_repository, "get_run_by_id", lambda *_: SimpleNamespace(
        run_id=run_id, model_name="Recommended", model_key="recommended", status="succeeded",
    ))
    monkeypatch.setattr(recommendation_repository, "get_current_selection", lambda *_: selection)
    monkeypatch.setattr(recommendation_repository, "list_selections_by_experiment", lambda *a, **k: [selection])
    monkeypatch.setattr(recommendation_repository, "list_artifacts_by_experiment", lambda *_: [artifact])

    dashboard = dashboard_service.get_experiment_dashboard(object(), experiment_id)
    validated = ExperimentDashboardResponse.model_validate(dashboard)
    assert validated.execution_overview.total_candidate_runs == 3
    assert validated.execution_overview.failed_runs == 1
    assert validated.final_retraining_run.run_id == final_run.run_id
    assert len(validated.recommendation.candidates) == 3
    assert validated.dataset.rows == 10
    assert "storage_uri" not in validated.artifacts[0].model_dump()


def test_dashboard_returns_none_for_unknown_experiment(monkeypatch):
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: None)
    assert dashboard_service.get_experiment_dashboard(object(), uuid4()) is None


def test_dashboard_with_no_execution_or_decision_data(monkeypatch):
    experiment_id = uuid4()
    now = datetime.now(timezone.utc)
    experiment = SimpleNamespace(
        experiment_id=experiment_id, name=None, dataset_filename=None,
        target_column="target", task_type="classification", use_case=None,
        status="planning", approval_status="pending", execution_status="not_started",
        current_plan_version=None, created_at=now, completed_at=None,
        dataset_profile=None,
    )
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: experiment)
    monkeypatch.setattr(experiment_service, "list_experiment_plans", lambda *_: [])
    monkeypatch.setattr(execution_repository, "summarize_runs_by_experiment", lambda *_: [])
    monkeypatch.setattr(execution_service, "build_experiment_comparison", lambda *_: {"models": []})
    monkeypatch.setattr(execution_repository, "get_latest_final_run", lambda *_: None)
    monkeypatch.setattr(recommendation_repository, "list_recommendations_by_experiment", lambda *a, **k: [])
    monkeypatch.setattr(recommendation_repository, "get_current_selection", lambda *_: None)
    monkeypatch.setattr(recommendation_repository, "list_selections_by_experiment", lambda *a, **k: [])
    monkeypatch.setattr(recommendation_repository, "list_artifacts_by_experiment", lambda *_: [])

    dashboard = dashboard_service.get_experiment_dashboard(object(), experiment_id)
    validated = ExperimentDashboardResponse.model_validate(dashboard)
    assert validated.dataset is None
    assert validated.execution_overview.total_candidate_runs == 0
    assert validated.final_retraining_run is None
    assert validated.recommendation is None
    assert validated.current_selection is None
    assert validated.selection_history == []
    assert validated.artifacts == []
