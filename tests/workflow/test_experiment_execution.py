
import json
from types import SimpleNamespace
from uuid import UUID

import pandas as pd
from langgraph.types import Command
from sklearn.datasets import make_classification

from app.schemas.experiment_plan import ExperimentPlan
from app.schemas.planner_response import PlannerResponse
from app.services import dataset_service
from app.workflow.graph import build_experiment_graph

MOCK_EXPERIMENT_ID = UUID(
    "00000000-0000-0000-0000-000000000003"
)

MOCK_PLAN_ID = UUID(
    "00000000-0000-0000-0000-000000000013"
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


def test_complete_experiment_execution_cycle(
    tmp_path,
    monkeypatch,
):
    # 1. Mock database experiment-record creation.
    monkeypatch.setattr(
        "app.workflow.nodes.create_experiment_record",
        lambda state: MOCK_EXPERIMENT_ID,
    )

    # 2. Mock plan-version persistence.
    monkeypatch.setattr(
        "app.workflow.nodes.save_plan_version",
        mock_save_plan_version,
    )

    # 3. Generate a small synthetic classification dataset.
    X, y = make_classification(
        n_samples=120,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        random_state=42,
    )

    df = pd.DataFrame(
        X,
        columns=[
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4",
        ],
    )

    df["target"] = y

    # 4. Use temporary storage for the test dataset.
    monkeypatch.setattr(
        dataset_service,
        "DATASET_STORAGE_DIR",
        tmp_path,
    )

    dataset_reference = dataset_service.store_dataset(df)

    # 5. Create a mocked initial experiment plan.
    mock_response = PlannerResponse(
        status="plan_generated",
        plan=ExperimentPlan(
            task_type="classification",
            candidate_models=["Logistic Regression"],
            primary_metric="recall",
            secondary_metric="f1",
            reasoning=(
                "Recall is prioritized to identify as many "
                "positive cases as possible, while F1 provides "
                "a balance between precision and recall."
            ),
        ),
    )

    monkeypatch.setattr(
        "app.workflow.nodes.get_plan_version",
        lambda plan_id, experiment_id: mock_response.plan.model_dump(),
    )
    monkeypatch.setattr(
        "app.workflow.nodes.update_experiment_execution_status",
        lambda *args, **kwargs: None,
    )

    def persist_fake(
        *, experiment_id, plan_id, model_results, preprocessing_config, random_seed
    ):
        persisted = []
        for index, (model_name, model_result) in enumerate(model_results.items()):
            run = SimpleNamespace(
                run_id=UUID(f"00000000-0000-0000-0000-{index + 100:012d}"),
                experiment_id=experiment_id,
                model_name=model_name,
                model_key="logistic_regression",
                status=model_result["status"],
            )
            metric_records = [
                SimpleNamespace(
                    metric_name=name,
                    metric_value=value,
                    metric_scope="test",
                    metric_details=None,
                )
                for name, value in (model_result["evaluation_metrics"] or {}).items()
                if isinstance(value, (int, float))
            ]
            persisted.append((run, metric_records))
        return persisted

    monkeypatch.setattr(
        "app.workflow.nodes.persist_candidate_execution", persist_fake
    )

    monkeypatch.setattr(
        "app.workflow.nodes.generate_experiment_plan",
        lambda **kwargs: mock_response,
    )

    # 6. Build the experiment graph.
    graph = build_experiment_graph()

    config = {
        "configurable": {
            "thread_id": "real-execution-test-001"
        }
    }

    initial_state = {
        "experiment_id": "EXP-EXECUTION-001",
        "dataset_reference": dataset_reference,
        "target_column": "target",
        "use_case": "Classify positive and negative cases",
        "task_type": "classification",
        "dataset_intelligence": {
            "dataset_overview": {
                "rows": 120,
                "columns": 5,
            },
            "target_analysis": {
                "class_distribution": {
                    "0": 60,
                    "1": 60,
                },
            },
        },
    }

    # 7. Start workflow.
    paused_result = graph.invoke(
        initial_state,
        config=config,
    )

    # Verify human approval is required before training.
    assert "__interrupt__" in paused_result
    assert paused_result["approval_status"] == "pending"
    assert paused_result["execution_status"] == "not_started"
    assert paused_result["plan_version"] == 1
    assert paused_result["current_plan_id"] == str(MOCK_PLAN_ID)

    # 8. Approve the experiment plan.
    approval_decision = {
        "action": "approve",
    }

    final_result = graph.invoke(
        Command(resume=approval_decision),
        config=config,
    )

    # 9. Verify human approval.
    assert final_result["approval_status"] == "approved"

    # 10. Verify actual M2 execution.
    assert final_result["execution_status"] in {
        "completed",
        "failed",
    }

    experiment_results = final_result["experiment_results"]

    assert experiment_results is not None

    # 11. Verify approved metrics reached M2.
    assert experiment_results["metric_configuration"] == {
        "primary_metric": "recall",
        "secondary_metric": "f1",
    }

    # 12. Verify model execution results.
    assert experiment_results["total_models"] == 1

    assert (
        experiment_results["successful_models"]
        + experiment_results["failed_models"]
        == experiment_results["total_models"]
    )

    assert isinstance(
        experiment_results["model_results"],
        dict,
    )

    # 13. Verify ranking information.
    assert "ranking" in experiment_results
    if experiment_results["ranking"]["ranking"]:
        ranked = experiment_results["ranking"]["ranking"][0]
        assert ranked["run_id"]
        assert ranked["experiment_id"] == str(MOCK_EXPERIMENT_ID)
        assert ranked["rank_position"] == 1

    # 14. Verify dataset intelligence is preserved.
    assert "dataset_intelligence" in experiment_results

    # 15. Verify execution results are JSON serializable.
    json.dumps(experiment_results)
