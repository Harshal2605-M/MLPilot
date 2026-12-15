from uuid import uuid4

import pandas as pd
import pytest

from app.ml.model_registry import get_selected_models
from app.services import artifact_service, dataset_service, recommendation_service


def _handoff(task_type="classification", model_name="Logistic Regression", model_config=None):
    return {
        "experiment_id": uuid4(), "selection_id": uuid4(), "selected_run_id": uuid4(),
        "model_key": model_name.lower().replace(" ", "_"), "model_name": model_name,
        "model_config": model_config or get_selected_models(task_type, [model_name])[model_name].get_params(deep=False),
        "preprocessing_config": {
            "numerical_analysis": {
                "signal": {"imputation_strategy": "mean", "scaling_strategy": "standard"}
            },
            "categorical_analysis": {}, "ordinal_categories": {},
            "approved_high_cardinality": [], "max_onehot_categories": 100,
        },
        "task_type": task_type, "target_column": "target",
        "dataset_reference": str(uuid4()), "dataset_hash": "a" * 64,
        "plan_id": uuid4(), "plan_version": 2,
    }


def _patch_handoff(monkeypatch, handoff, frame, dataset_hash="a" * 64):
    monkeypatch.setattr(recommendation_service, "get_selection_handoff", lambda *_: handoff)
    monkeypatch.setattr(
        dataset_service, "load_dataset_snapshot",
        lambda *_: (frame, {"dataset_hash": dataset_hash}),
    )


def test_final_training_reconstructs_full_feature_pipeline_and_excludes_target(monkeypatch):
    handoff = _handoff()
    frame = pd.DataFrame({"signal": [0.0, 1.0, 2.0, 3.0], "target": ["no", "yes", "no", "yes"]})
    _patch_handoff(monkeypatch, handoff, frame)

    context = artifact_service._prepare_final_training(object(), handoff["experiment_id"])

    assert len(context.features) == len(frame)
    assert list(context.features.columns) == ["signal"]
    assert context.target.tolist() == frame["target"].tolist()
    assert set(context.pipeline.named_steps) == {"preprocessing", "model"}
    assert context.pipeline.named_steps["model"].__class__.__name__ == "LogisticRegression"


def test_final_training_rejects_dataset_identity_mismatch(monkeypatch):
    handoff = _handoff()
    frame = pd.DataFrame({"signal": [0.0, 1.0], "target": ["no", "yes"]})
    _patch_handoff(monkeypatch, handoff, frame, dataset_hash="b" * 64)

    with pytest.raises(ValueError, match="dataset hash"):
        artifact_service._prepare_final_training(object(), handoff["experiment_id"])


def test_final_training_rejects_missing_target(monkeypatch):
    handoff = _handoff()
    frame = pd.DataFrame({"signal": [0.0, 1.0], "label": ["no", "yes"]})
    _patch_handoff(monkeypatch, handoff, frame)

    with pytest.raises(ValueError, match="target column is missing"):
        artifact_service._prepare_final_training(object(), handoff["experiment_id"])


def test_final_training_rejects_invalid_model_configuration(monkeypatch):
    handoff = _handoff(model_config={"not_a_logistic_parameter": 1})
    frame = pd.DataFrame({"signal": [0.0, 1.0], "target": ["no", "yes"]})
    _patch_handoff(monkeypatch, handoff, frame)

    with pytest.raises(ValueError, match="configuration is invalid"):
        artifact_service._prepare_final_training(object(), handoff["experiment_id"])
