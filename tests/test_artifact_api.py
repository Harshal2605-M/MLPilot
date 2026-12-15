from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.repositories import execution_repository, recommendation_repository
from app.services import artifact_service, experiment_service, recommendation_service


@pytest.fixture
def client():
    app.dependency_overrides[get_db] = lambda: iter([object()])
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_db, None)


def test_artifact_status_returns_public_metadata_only(client, monkeypatch):
    experiment_id = uuid4()
    artifact = SimpleNamespace(
        artifact_id=uuid4(), final_run_id=uuid4(), selection_id=uuid4(),
        status="verified", artifact_type="model_pipeline", file_name="model.pkl",
        file_format="pkl", size_bytes=123, checksum_sha256="a" * 64,
        created_at=datetime.now(UTC), storage_uri="/private/path/model.pkl",
        artifact_metadata={"model_config": {"secret": True}},
    )
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: object())
    monkeypatch.setattr(artifact_service, "get_current_selection_artifact", lambda *_: artifact)
    monkeypatch.setattr(artifact_service, "verify_artifact_file", lambda *_: object())

    response = client.get(f"/api/v1/experiments/{experiment_id}/artifact")

    assert response.status_code == 200
    assert response.json()["artifact_id"] == str(artifact.artifact_id)
    assert response.json()["checksum_sha256"] == "a" * 64
    assert "storage_uri" not in response.json()
    assert "model_config" not in response.json()


def test_artifact_download_requires_verified_owned_artifact(client, monkeypatch, tmp_path):
    artifact_id, experiment_id, selection_id, run_id = (uuid4() for _ in range(4))
    artifact = SimpleNamespace(
        artifact_id=artifact_id, experiment_id=experiment_id,
        selection_id=selection_id, final_run_id=run_id, status="verified",
        file_name="model.pkl",
    )
    run = SimpleNamespace(run_id=run_id, experiment_id=experiment_id, run_type="final_training")
    selection = SimpleNamespace(selection_id=selection_id)
    path = tmp_path / "model.pkl"
    path.write_bytes(b"artifact")
    monkeypatch.setattr(recommendation_repository, "get_artifact_by_id", lambda *_: artifact)
    monkeypatch.setattr(execution_repository, "get_run_by_id", lambda *_: run)
    monkeypatch.setattr(recommendation_service, "get_current_model_selection", lambda *_: selection)
    monkeypatch.setattr(artifact_service, "verify_artifact_file", lambda *_: path)

    response = client.get(f"/api/v1/artifacts/{artifact_id}/download")

    assert response.status_code == 200
    assert response.content == b"artifact"


def test_incomplete_artifact_cannot_be_downloaded(client, monkeypatch):
    artifact_id = uuid4()
    artifact = SimpleNamespace(artifact_id=artifact_id, status="generating")
    monkeypatch.setattr(recommendation_repository, "get_artifact_by_id", lambda *_: artifact)

    response = client.get(f"/api/v1/artifacts/{artifact_id}/download")

    assert response.status_code == 409


def test_retry_resumes_only_final_training_node(client, monkeypatch):
    experiment_id = uuid4()
    graph_calls = []

    class Graph:
        def get_state(self, _config):
            return SimpleNamespace(values={"experiment_id": str(experiment_id), "selection_status": "selected"})

        def invoke(self, command, config):
            graph_calls.append((command, config))

    artifact = SimpleNamespace(
        artifact_id=uuid4(), final_run_id=uuid4(), selection_id=uuid4(),
        status="verified", artifact_type="model_pipeline", file_name="model.pkl",
        file_format="pkl", size_bytes=12, checksum_sha256="a" * 64,
        created_at=datetime.now(UTC), artifact_metadata={},
    )
    monkeypatch.setattr(experiment_service, "get_experiment", lambda *_: object())
    monkeypatch.setattr(recommendation_service, "get_current_model_selection", lambda *_: object())
    monkeypatch.setattr(artifact_service, "get_current_selection_artifact", lambda *_: artifact)
    app.state.experiment_graph = Graph()

    response = client.post(f"/api/v1/experiments/{experiment_id}/artifact/retry")

    assert response.status_code == 200
    assert len(graph_calls) == 1
    assert graph_calls[0][0].goto == "final_training"
