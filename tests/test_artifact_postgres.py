import hashlib
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sqlalchemy import delete, select, text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import SessionLocal
from app.ml.model_registry import get_selected_models
from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan
from app.models.model_artifact import ModelArtifact
from app.models.model_run import ModelRun
from app.models.model_selection import ModelSelection
from app.models.run_metric import RunMetric
from app.services import artifact_service, dataset_service


def _postgres_available():
    try:
        with SessionLocal() as db:
            return db.bind.dialect.name == "postgresql" and db.execute(text("SELECT 1")).scalar() == 1
    except SQLAlchemyError:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_available(), reason="Configured PostgreSQL integration database is unavailable."
)


@pytest.mark.parametrize(
    ("task_type", "model_name", "target", "primary_metric"),
    [
        ("classification", "Logistic Regression", ["no", "yes"] * 8, "accuracy"),
        ("regression", "Linear Regression", [float(i * 2 + 1) for i in range(16)], "r2"),
    ],
)
def test_full_data_artifact_persists_and_reuses_selection(
    monkeypatch, tmp_path, task_type, model_name, target, primary_metric
):
    experiment_id, plan_id, selection_id, candidate_run_id = (uuid4() for _ in range(4))
    dataset_reference = str(uuid4())
    dataset_dir = tmp_path / "uploads"
    artifact_dir = tmp_path / "artifacts"
    dataset_dir.mkdir()
    monkeypatch.setattr(dataset_service, "DATASET_STORAGE_DIR", dataset_dir)
    monkeypatch.setattr(artifact_service.settings, "artifact_storage_dir", str(artifact_dir))

    frame = pd.DataFrame({"feature": list(range(16)), "target": target})
    dataset_path = dataset_dir / f"{dataset_reference}.csv"
    dataset_path.write_text(frame.to_csv(index=False), encoding="utf-8")
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    estimator = get_selected_models(task_type, [model_name])[model_name]
    model_config = estimator.get_params(deep=False)
    metric_value = 0.9

    try:
        with SessionLocal.begin() as db:
            db.add(Experiment(
                experiment_id=experiment_id, name="M5.10 isolated verification",
                dataset_reference=dataset_reference, dataset_hash=dataset_hash,
                target_column="target", task_type=task_type, use_case="integration test",
                status="completed", approval_status="approved", execution_status="completed",
                current_plan_version=1, execution_config={}, dataset_profile={},
            ))
            db.add(ExperimentPlan(
                plan_id=plan_id, experiment_id=experiment_id, version=1,
                plan_data={"candidate_models": [model_name], "primary_metric": primary_metric},
                created_by="user",
            ))
            db.add(ModelRun(
                run_id=candidate_run_id, experiment_id=experiment_id, plan_id=plan_id,
                run_type="candidate", training_scope="train", model_name=model_name,
                model_key=model_name.lower().replace(" ", "_"), model_config=model_config,
                preprocessing_config={
                    "numerical_analysis": {
                        "feature": {"imputation_strategy": "mean", "scaling_strategy": "standard"}
                    },
                    "categorical_analysis": {}, "ordinal_categories": {},
                    "approved_high_cardinality": [], "max_onehot_categories": 100,
                },
                status="completed",
            ))
            db.add(RunMetric(
                run_id=candidate_run_id, metric_name=primary_metric,
                metric_value=metric_value, metric_scope="test", metric_details={"fixture": True},
            ))
            db.add(ModelSelection(
                selection_id=selection_id, experiment_id=experiment_id,
                selected_run_id=candidate_run_id, selection_source="user",
                decision_type="selected_without_recommendation", idempotency_key=uuid4(),
                is_current=True,
            ))

        original_fit = Pipeline.fit
        fit_calls = []

        def counted_fit(pipeline, features, labels, **kwargs):
            fit_calls.append(1)
            return original_fit(pipeline, features, labels, **kwargs)

        monkeypatch.setattr(Pipeline, "fit", counted_fit)
        original_dump = artifact_service.joblib.dump

        def fail_once(*_args, **_kwargs):
            raise OSError("isolated serialization failure")

        monkeypatch.setattr(artifact_service.joblib, "dump", fail_once)
        with pytest.raises(OSError, match="isolated serialization failure"):
            artifact_service.generate_final_artifact(experiment_id)
        with SessionLocal() as db:
            failed_artifact = db.scalar(select(ModelArtifact).where(
                ModelArtifact.selection_id == selection_id
            ))
            failed_run = db.scalar(select(ModelRun).where(
                ModelRun.experiment_id == experiment_id,
                ModelRun.run_type == "final_training",
            ))
            assert failed_artifact.status == "failed"
            assert failed_run.status == "failed"
        assert not list(artifact_dir.glob("*.tmp"))
        monkeypatch.setattr(artifact_service.joblib, "dump", original_dump)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(artifact_service.generate_final_artifact, experiment_id) for _ in range(2)]
            results = []
            for future in futures:
                try:
                    results.append(future.result())
                except artifact_service.ArtifactGenerationInProgress:
                    pass
        assert results
        first = results[0]
        assert first.status == "verified"
        artifact_path = artifact_dir / first.file_name
        assert artifact_path.is_file() and artifact_path.stat().st_size > 0
        assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == first.checksum_sha256
        assert artifact_service.verify_artifact_file(first) == artifact_path

        second = artifact_service.generate_final_artifact(experiment_id)
        assert second.artifact_id == first.artifact_id
        assert second.final_run_id == first.final_run_id
        assert len(fit_calls) == 2, "A successful retry fits once after the one failed serialization attempt."
        assert not list(artifact_dir.glob("*.tmp"))
        with SessionLocal() as db:
            artifacts = db.scalars(select(ModelArtifact).where(
                ModelArtifact.selection_id == selection_id
            )).all()
            final_runs = db.scalars(select(ModelRun).where(
                ModelRun.experiment_id == experiment_id,
                ModelRun.run_type == "final_training",
            )).all()
            assert len(artifacts) == 1
            assert len(final_runs) == 1 and final_runs[0].status == "completed"
            assert db.scalar(select(RunMetric).where(RunMetric.run_id == candidate_run_id)) is not None
    finally:
        with SessionLocal.begin() as db:
            db.execute(delete(ModelArtifact).where(ModelArtifact.experiment_id == experiment_id))
            db.execute(delete(ModelSelection).where(ModelSelection.experiment_id == experiment_id))
            run_ids = select(ModelRun.run_id).where(ModelRun.experiment_id == experiment_id)
            db.execute(delete(RunMetric).where(RunMetric.run_id.in_(run_ids)))
            db.execute(delete(ModelRun).where(ModelRun.experiment_id == experiment_id))
            db.execute(delete(ExperimentPlan).where(ExperimentPlan.experiment_id == experiment_id))
            db.execute(delete(Experiment).where(Experiment.experiment_id == experiment_id))
