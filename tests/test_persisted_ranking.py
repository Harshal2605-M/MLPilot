from types import SimpleNamespace
from uuid import UUID

from app.services import execution_service


def test_candidate_persistence_is_atomic_by_batch_and_retry_safe(monkeypatch):
    experiment_id = UUID("10000000-0000-0000-0000-000000000001")
    plan_id = UUID("20000000-0000-0000-0000-000000000002")
    experiment = SimpleNamespace(execution_status="running", status="running")
    runs = {}
    metrics = {}
    counters = {"runs": 0, "metrics": 0}

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, model, key):
            return experiment

    class SessionFactory:
        @staticmethod
        def begin():
            return FakeSession()

    monkeypatch.setattr(execution_service, "SessionLocal", SessionFactory)

    def find_run(db, run_id):
        return runs.get(run_id)

    def create_run(db, data):
        run = SimpleNamespace(**data)
        runs[run.run_id] = run
        counters["runs"] += 1
        return run

    def create_metrics(db, run_id, records):
        metrics[run_id] = [SimpleNamespace(run_id=run_id, **record) for record in records]
        counters["metrics"] += len(records)
        return metrics[run_id]

    def get_metrics(db, run_id):
        return metrics.get(run_id, [])

    monkeypatch.setattr(execution_service.execution_repository, "get_run_by_id", find_run)
    monkeypatch.setattr(execution_service.execution_repository, "create_run", create_run)
    monkeypatch.setattr(execution_service.execution_repository, "create_metrics", create_metrics)
    monkeypatch.setattr(execution_service.execution_repository, "get_metrics_by_run", get_metrics)

    model_results = {
        "Logistic Regression": {
            "status": "completed",
            "model": SimpleNamespace(
                named_steps={"model": SimpleNamespace(
                    get_params=lambda deep=False: {"max_iter": 1000, "random_state": 42}
                )}
            ),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "evaluation_metrics": {
                "accuracy": 0.9,
                "precision_weighted": 0.9,
                "recall_weighted": 0.9,
                "f1_weighted": 0.9,
                "precision_macro": 0.8,
                "recall_macro": 0.8,
                "f1_macro": 0.8,
                "class_metrics": {"positive": {"f1_score": 0.8, "support": 10}},
                "confusion_matrix": [[8, 2], [1, 9]],
                "class_labels": ["negative", "positive"],
            },
        },
        "Decision Tree": {
            "status": "failed",
            "model": None,
            "started_at": None,
            "completed_at": None,
            "error": "fit failed",
            "evaluation_metrics": None,
        },
    }
    preprocessing = {"numeric_columns": ["age"], "max_onehot_categories": 100}
    persisted = execution_service.persist_candidate_execution(
        experiment_id, plan_id, model_results, preprocessing
    )

    assert len(runs) == 2
    assert counters["runs"] == 2
    assert len(metrics[persisted[0][0].run_id]) == 7
    assert metrics[persisted[0][0].run_id][0].metric_details["confusion_matrix"] == [[8, 2], [1, 9]]
    assert metrics[persisted[0][0].run_id][0].metric_scope == "test"
    assert persisted[1][0].status == "failed"
    assert not metrics.get(persisted[1][0].run_id)
    assert persisted[0][0].model_config == {"max_iter": 1000, "random_state": 42}
    assert persisted[0][0].preprocessing_config == preprocessing

    execution_service.persist_candidate_execution(
        experiment_id, plan_id, model_results, preprocessing
    )
    assert counters["runs"] == 2
    assert counters["metrics"] == 7


def test_ranking_uses_persisted_metrics_and_includes_run_evidence():
    experiment_id = UUID("30000000-0000-0000-0000-000000000003")
    good_run = SimpleNamespace(
        run_id=UUID("40000000-0000-0000-0000-000000000004"),
        experiment_id=experiment_id,
        model_name="Logistic Regression",
        model_key="logistic_regression",
        status="completed",
    )
    failed_run = SimpleNamespace(
        run_id=UUID("50000000-0000-0000-0000-000000000005"),
        experiment_id=experiment_id,
        model_name="Decision Tree",
        model_key="decision_tree",
        status="failed",
    )
    good_metrics = [
        SimpleNamespace(
            metric_name="recall_weighted",
            metric_value=0.9,
            metric_scope="test",
            metric_details=None,
        ),
        SimpleNamespace(
            metric_name="accuracy",
            metric_value=0.85,
            metric_scope="test",
            metric_details={"class_metrics": {"positive": {"recall": 0.8}}},
        ),
    ]
    failed_metrics = [
        SimpleNamespace(
            metric_name="recall_weighted",
            metric_value=1.0,
            metric_scope="test",
            metric_details=None,
        )
    ]

    result = execution_service.rank_persisted_candidate_runs(
        [(failed_run, failed_metrics), (good_run, good_metrics)],
        {"primary_metric": "recall", "secondary_metric": None},
    )

    assert result["top_models"] == ["Logistic Regression"]
    assert result["excluded_models"]["Decision Tree"] == "Model training was not completed"
    ranked = result["ranking"][0]
    assert ranked["run_id"] == str(good_run.run_id)
    assert ranked["experiment_id"] == str(experiment_id)
    assert ranked["rank_position"] == 1
    assert ranked["primary_metric_name"] == "recall_weighted"
    assert ranked["evaluation_evidence"][1]["metric_details"] == good_metrics[1].metric_details
