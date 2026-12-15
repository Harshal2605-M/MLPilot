"""Final full-data retraining and verified model artifact lifecycle."""

import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import settings
from app.db.engine import engine
from app.db.session import SessionLocal
from app.ml.model_pipeline import build_model_pipeline
from app.ml.model_registry import get_selected_models
from app.ml.preparation import prepare_dataset
from app.models.experiment import Experiment
from app.models.model_artifact import ModelArtifact
from app.repositories import execution_repository, recommendation_repository
from app.services import dataset_service, recommendation_service

logger = logging.getLogger(__name__)
_local_locks_guard = threading.Lock()
_local_locks: dict[UUID, threading.Lock] = {}


class ArtifactGenerationInProgress(RuntimeError):
    """Another worker is currently generating this experiment's artifact."""


class FinalTrainingContext:
    def __init__(self, handoff: dict, dataset: pd.DataFrame, features: pd.DataFrame,
                 target: pd.Series, pipeline: Pipeline, config_hash: str):
        self.handoff = handoff
        self.dataset = dataset
        self.features = features
        self.target = target
        self.pipeline = pipeline
        self.config_hash = config_hash


def _artifact_directory() -> Path:
    configured = Path(settings.artifact_storage_dir).expanduser()
    if not configured.is_absolute():
        configured = Path(__file__).resolve().parents[2] / configured
    return configured.resolve()


def _artifact_path(selection_id: UUID) -> Path:
    return _artifact_directory() / f"{selection_id}.pkl"


@contextmanager
def _generation_lock(experiment_id: UUID) -> Iterator[None]:
    """Serialize workers across processes without holding a DB transaction."""
    if engine.dialect.name == "postgresql":
        connection = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        lock_key = uuid5(NAMESPACE_URL, f"mlpilot:artifact:{experiment_id}").int & 0x7FFFFFFFFFFFFFFF
        acquired = False
        try:
            acquired = bool(connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": lock_key},
            ).scalar())
            if not acquired:
                raise ArtifactGenerationInProgress("Artifact generation is already running.")
            yield
        finally:
            if acquired:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key},
                )
            connection.close()
        return

    with _local_locks_guard:
        lock = _local_locks.setdefault(experiment_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise ArtifactGenerationInProgress("Artifact generation is already running.")
    try:
        yield
    finally:
        lock.release()


def _configuration_hash(handoff: dict) -> str:
    identity = {
        "selection_id": str(handoff["selection_id"]),
        "selected_run_id": str(handoff["selected_run_id"]),
        "plan_id": str(handoff["plan_id"]),
        "plan_version": handoff["plan_version"],
        "model_key": handoff["model_key"],
        "model_config": handoff["model_config"],
        "preprocessing_config": handoff["preprocessing_config"],
        "task_type": handoff["task_type"],
        "target_column": handoff["target_column"],
        "dataset_hash": handoff["dataset_hash"],
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _prepare_final_training(db: Session, experiment_id: UUID) -> FinalTrainingContext:
    handoff = recommendation_service.get_selection_handoff(db, experiment_id)
    if handoff is None:
        raise ValueError("A persisted current human selection is required.")
    if handoff["experiment_id"] != experiment_id:
        raise ValueError("Persisted selection belongs to another experiment.")

    try:
        dataset, actual_dataset = dataset_service.load_dataset_snapshot(
            handoff["dataset_reference"]
        )
    except ValueError as exc:
        raise ValueError(f"Original dataset is unavailable: {exc}") from exc
    if actual_dataset["dataset_hash"] != handoff["dataset_hash"]:
        raise ValueError("Stored dataset identity does not match the experiment dataset hash.")
    if handoff["target_column"] not in dataset.columns:
        raise ValueError("The configured target column is missing from the original dataset.")

    features, target, _excluded = prepare_dataset(dataset, handoff["target_column"])
    preprocessing = handoff["preprocessing_config"]
    model_config = handoff["model_config"]
    if not isinstance(preprocessing, dict) or not isinstance(model_config, dict):
        raise ValueError("Persisted model or preprocessing configuration is invalid.")  # noqa: TRY004
    numerical_analysis = preprocessing.get("numerical_analysis")
    categorical_analysis = preprocessing.get("categorical_analysis")
    ordinal_categories = preprocessing.get("ordinal_categories", {})
    approved_high_cardinality = preprocessing.get("approved_high_cardinality", [])
    max_categories = preprocessing.get("max_onehot_categories", 100)
    if (
        not isinstance(numerical_analysis, dict)
        or not isinstance(categorical_analysis, dict)
        or not isinstance(ordinal_categories, dict)
        or not isinstance(approved_high_cardinality, (list, tuple, set))
        or not isinstance(max_categories, int)
        or isinstance(max_categories, bool)
        or max_categories < 1
    ):
        raise ValueError("Persisted preprocessing configuration is incomplete or invalid.")
    feature_names = set(features.columns)
    configured_names = set(numerical_analysis) | set(categorical_analysis)
    if handoff["target_column"] in configured_names:
        raise ValueError("The target column cannot be included in model features.")
    if not configured_names.issubset(feature_names):
        raise ValueError("Preprocessing configuration references missing feature columns.")
    if set(ordinal_categories) - set(categorical_analysis):
        raise ValueError("Ordinal preprocessing references an unconfigured feature.")
    if any(not isinstance(categories, list) or not categories for categories in ordinal_categories.values()):
        raise ValueError("Persisted ordinal category configuration is invalid.")

    try:
        expected_model_key = re.sub(
            r"[^a-z0-9]+", "_", handoff["model_name"].lower()
        ).strip("_")
        if handoff["model_key"] != expected_model_key:
            raise ValueError("Selected model identifier does not match the registered model.")
        registered = get_selected_models(handoff["task_type"], [handoff["model_name"]])
        estimator = registered[handoff["model_name"]]
        supported_parameters = estimator.get_params(deep=False)
        unknown_parameters = set(model_config) - set(supported_parameters)
        if unknown_parameters:
            raise ValueError(f"Unsupported model configuration parameters: {sorted(unknown_parameters)}")
        estimator.set_params(**model_config)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Selected model configuration is invalid: {exc}") from exc

    numeric_columns = list(numerical_analysis)
    ordinal_names = set(ordinal_categories)
    nominal_columns = [name for name in categorical_analysis if name not in ordinal_names]
    pipeline = build_model_pipeline(
        numerical_columns=numeric_columns,
        nominal_columns=nominal_columns,
        numerical_analysis=numerical_analysis,
        categorical_analysis=categorical_analysis,
        model=estimator,
        ordinal_categories=ordinal_categories,
        approved_high_cardinality=list(approved_high_cardinality),
        max_onehot_categories=max_categories,
    )
    return FinalTrainingContext(
        handoff, dataset, features, target, pipeline,
        _configuration_hash(handoff),
    )


def _verify_pipeline(path: Path, expected_model_name: str, sample: pd.DataFrame) -> bool:
    try:
        loaded = joblib.load(path)
        if not isinstance(loaded, Pipeline) or not {"preprocessing", "model"}.issubset(loaded.named_steps):
            return False
        if not _model_class_matches(loaded, expected_model_name):
            return False
        predictions = loaded.predict(sample)
        return len(predictions) == len(sample)
    except Exception:  # noqa: BLE001 - artifact verification must fail closed
        return False


def _verified_artifact(artifact: ModelArtifact, path: Path, context: FinalTrainingContext) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    metadata = artifact.artifact_metadata or {}
    if metadata.get("configuration_hash") != context.config_hash:
        return False
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if artifact.status == "verified" and checksum != artifact.checksum_sha256:
        return False
    return _verify_pipeline(path, context.handoff["model_name"], context.features.head(1))


def generate_final_artifact(experiment_id: UUID) -> ModelArtifact:
    """Fit the selected pipeline on all rows and persist one verified artifact."""
    with _generation_lock(experiment_id):
        with SessionLocal() as db:
            context = _prepare_final_training(db, experiment_id)
        handoff = context.handoff
        selection_id = handoff["selection_id"]
        final_run_id = uuid5(NAMESPACE_URL, f"mlpilot:final-run:{selection_id}")
        artifact_id = uuid5(NAMESPACE_URL, f"mlpilot:artifact:{selection_id}")
        artifact_path = _artifact_path(selection_id)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)

        with SessionLocal.begin() as db:
            experiment = db.scalar(
                select(Experiment)
                .where(Experiment.experiment_id == experiment_id)
                .with_for_update()
            )
            if experiment is None:
                raise LookupError("Experiment not found.")
            current = recommendation_service.get_selection_handoff(db, experiment_id)
            if current is None or current["selection_id"] != selection_id:
                raise ValueError("Human selection changed before final training started.")
            final_run = execution_repository.get_run_by_id(db, final_run_id)
            artifact = recommendation_repository.get_artifact_by_selection(db, selection_id)
            if artifact is not None and _verified_artifact(artifact, artifact_path, context):
                if artifact.status != "verified":
                    artifact.status = "verified"
                    artifact.size_bytes = artifact_path.stat().st_size
                    artifact.checksum_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                    artifact.artifact_metadata = {
                        **(artifact.artifact_metadata or {}),
                        "recovered_after_interruption": True,
                    }
                    if final_run is not None:
                        final_run.status = "completed"
                        final_run.completed_at = datetime.now(UTC)
                return artifact

            if final_run is None:
                final_run = execution_repository.create_run(db, {
                    "run_id": final_run_id,
                    "experiment_id": experiment_id,
                    "plan_id": handoff["plan_id"],
                    "parent_run_id": handoff["selected_run_id"],
                    "run_type": "final_training",
                    "training_scope": "full_data",
                    "model_name": handoff["model_name"],
                    "model_key": handoff["model_key"],
                    "model_config": handoff["model_config"],
                    "preprocessing_config": handoff["preprocessing_config"],
                    "random_seed": None,
                    "status": "running",
                    "started_at": datetime.now(UTC),
                    "completed_at": None,
                    "error_code": None,
                    "error_message": None,
                })
            else:
                final_run.status = "running"
                final_run.started_at = datetime.now(UTC)
                final_run.completed_at = None
                final_run.error_code = None
                final_run.error_message = None

            metadata = {
                "configuration_hash": context.config_hash,
                "dataset_hash": handoff["dataset_hash"],
                "training_rows": len(context.features),
                "training_scope": "full_data",
                "target_column": handoff["target_column"],
                "plan_id": str(handoff["plan_id"]),
                "plan_version": handoff["plan_version"],
            }
            artifact_data = {
                "artifact_id": artifact_id,
                "experiment_id": experiment_id,
                "final_run_id": final_run_id,
                "selection_id": selection_id,
                "artifact_type": "model_pipeline",
                "storage_uri": str(artifact_path),
                "file_name": artifact_path.name,
                "file_format": "pkl",
                "size_bytes": None,
                "checksum_sha256": "0" * 64,
                "artifact_metadata": metadata,
                "status": "generating",
            }
            if artifact is None:
                artifact = recommendation_repository.create_artifact(db, artifact_data)
            else:
                for name, value in artifact_data.items():
                    if name != "artifact_id":
                        setattr(artifact, name, value)

        temporary_path = artifact_path.with_name(f".{selection_id}.{uuid4().hex}.tmp")
        try:
            context.pipeline.fit(context.features, context.target)
            if not _verify_fitted_pipeline(context.pipeline, context.handoff["model_name"], context.features.head(1)):
                raise ValueError("Fitted model pipeline failed its prediction smoke test.")
            joblib.dump(context.pipeline, temporary_path)
            if not temporary_path.is_file() or temporary_path.stat().st_size <= 0:
                raise OSError("Serialized artifact is empty.")
            os.replace(temporary_path, artifact_path)
            if not _verify_pipeline(artifact_path, context.handoff["model_name"], context.features.head(1)):
                raise ValueError("Reloaded model artifact failed verification.")
            checksum = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            size = artifact_path.stat().st_size
            with SessionLocal.begin() as db:
                experiment = db.scalar(
                    select(Experiment)
                    .where(Experiment.experiment_id == experiment_id)
                    .with_for_update()
                )
                current = recommendation_service.get_selection_handoff(db, experiment_id)
                if experiment is None or current is None or current["selection_id"] != selection_id:
                    raise ValueError("Human selection changed during final training.")
                final_run = execution_repository.get_run_by_id(db, final_run_id)
                artifact = recommendation_repository.get_artifact_by_selection(db, selection_id)
                if final_run is None or artifact is None:
                    raise RuntimeError("Final run or artifact record disappeared during generation.")
                final_run.status = "completed"
                final_run.started_at = final_run.started_at or datetime.now(UTC)
                final_run.completed_at = datetime.now(UTC)
                artifact.status = "verified"
                artifact.size_bytes = size
                artifact.checksum_sha256 = checksum
                artifact.artifact_metadata = {
                    **(artifact.artifact_metadata or {}),
                    "sklearn_pipeline_steps": list(context.pipeline.named_steps),
                }
                db.flush()
                return artifact
        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            artifact_path.unlink(missing_ok=True)
            _persist_failure(experiment_id, final_run_id, selection_id, exc)
            raise
        finally:
            temporary_path.unlink(missing_ok=True)


def _verify_fitted_pipeline(pipeline: Pipeline, model_name: str, sample: pd.DataFrame) -> bool:
    if not isinstance(pipeline, Pipeline) or not {"preprocessing", "model"}.issubset(pipeline.named_steps):
        return False
    return _verify_pipeline_object(pipeline, model_name, sample)


def _verify_pipeline_object(pipeline: Pipeline, model_name: str, sample: pd.DataFrame) -> bool:
    try:
        predictions = pipeline.predict(sample)
        return len(predictions) == len(sample) and _model_class_matches(pipeline, model_name)
    except Exception:  # noqa: BLE001 - smoke test failure makes artifact invalid
        return False


def _model_class_matches(pipeline: Pipeline, model_name: str) -> bool:
    expected = {
        "Logistic Regression": "LogisticRegression",
        "Decision Tree": ("DecisionTreeClassifier", "DecisionTreeRegressor"),
        "Random Forest": ("RandomForestClassifier", "RandomForestRegressor"),
        "K-Nearest Neighbors": ("KNeighborsClassifier", "KNeighborsRegressor"),
        "Support Vector Machine": "SVC",
        "Linear Regression": "LinearRegression",
        "Support Vector Regression": "SVR",
    }.get(model_name)
    actual = pipeline.named_steps["model"].__class__.__name__
    return actual in expected if isinstance(expected, tuple) else actual == expected


def _persist_failure(experiment_id: UUID, run_id: UUID, selection_id: UUID, exc: Exception) -> None:
    try:
        with SessionLocal.begin() as db:
            final_run = execution_repository.get_run_by_id(db, run_id)
            artifact = recommendation_repository.get_artifact_by_selection(db, selection_id)
            now_metadata = {
                **((artifact.artifact_metadata or {}) if artifact is not None else {}),
                "failure_type": type(exc).__name__,
                "failure_message": str(exc)[:1000],
            }
            if final_run is not None:
                final_run.status = "failed"
                final_run.error_code = "final_artifact_generation_failed"
                final_run.error_message = str(exc)[:2000]
            if artifact is not None:
                artifact.status = "failed"
                artifact.artifact_metadata = now_metadata
    except Exception:
        logger.exception("Unable to persist final artifact failure for experiment %s", experiment_id)


def get_current_selection_artifact(db: Session, experiment_id: UUID) -> ModelArtifact | None:
    selection = recommendation_repository.get_current_selection(db, experiment_id)
    if selection is None:
        return None
    return recommendation_repository.get_artifact_by_experiment(
        db, experiment_id, selection.selection_id
    )


def retry_final_artifact(experiment_id: UUID) -> ModelArtifact:
    return generate_final_artifact(experiment_id)


def verify_artifact_file(artifact: ModelArtifact) -> Path | None:
    """Return the private artifact path only when its file matches persisted integrity data."""
    if artifact.status != "verified" or not artifact.file_name:
        return None
    directory = _artifact_directory()
    path = (directory / artifact.file_name).resolve()
    if path.parent != directory or not path.is_file() or path.stat().st_size <= 0:
        return None
    if path.stat().st_size != artifact.size_bytes:
        return None
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return path if checksum == artifact.checksum_sha256 else None
