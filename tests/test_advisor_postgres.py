import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.exc import SQLAlchemyError

from app.database import create_connection_pool
from app.db.session import SessionLocal
from app.models.approval_decision import ApprovalDecision
from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan
from app.models.model_recommendation import ModelRecommendation
from app.models.model_run import ModelRun
from app.models.model_selection import ModelSelection
from app.models.recommendation_candidate import RecommendationCandidate
from app.models.run_metric import RunMetric
from app.schemas.advisor_response import (
    AdvisorResponse,
    CandidateAnalysis,
    EvidenceObservation,
)
from app.schemas.experiment_plan import ExperimentPlan as ExperimentPlanSchema
from app.services import recommendation_service
from app.services.advisor_evidence_service import build_advisor_evidence
from app.services.workflow_persistence_service import record_approval_audit
from app.workflow.graph import build_experiment_graph
from app.workflow.nodes import await_model_selection_node, selection_waiting_node
from app.workflow.state import ExperimentState


def _postgres_available():
    try:
        with SessionLocal() as db:
            return db.bind.dialect.name == "postgresql" and db.execute(text("SELECT 1")).scalar() == 1
    except SQLAlchemyError:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_available(), reason="Configured PostgreSQL integration database is unavailable."
)


@pytest.fixture
def postgres_experiment_id():
    experiment_id = uuid4()
    yield experiment_id
    with SessionLocal.begin() as db:
        db.execute(delete(ModelSelection).where(
            ModelSelection.experiment_id == experiment_id
        ))
        db.execute(delete(ApprovalDecision).where(
            ApprovalDecision.experiment_id == experiment_id
        ))
        recommendation_ids = select(ModelRecommendation.recommendation_id).where(
            ModelRecommendation.experiment_id == experiment_id
        )
        db.execute(delete(RecommendationCandidate).where(
            RecommendationCandidate.recommendation_id.in_(recommendation_ids)
        ))
        db.execute(delete(ModelRecommendation).where(
            ModelRecommendation.experiment_id == experiment_id
        ))
        run_ids = select(ModelRun.run_id).where(ModelRun.experiment_id == experiment_id)
        db.execute(delete(RunMetric).where(RunMetric.run_id.in_(run_ids)))
        db.execute(delete(ModelRun).where(ModelRun.experiment_id == experiment_id))
        db.execute(delete(ExperimentPlan).where(ExperimentPlan.experiment_id == experiment_id))
        db.execute(delete(Experiment).where(Experiment.experiment_id == experiment_id))


def test_postgres_human_selection_idempotency_revision_and_handoff(postgres_experiment_id):
    experiment_id = postgres_experiment_id
    plan_id = uuid4()
    plan_schema = ExperimentPlanSchema(
        task_type="classification",
        candidate_models=["Logistic Regression", "Decision Tree"],
        primary_metric="accuracy",
        secondary_metric=None,
        reasoning="Choose a predictive classifier.",
    )
    first_id, second_id = uuid4(), uuid4()
    recommendation_id = uuid4()
    historical_plan_id = uuid4()
    with SessionLocal.begin() as db:
        db.add(Experiment(
            experiment_id=experiment_id, name="Human selection integration",
            dataset_reference="isolated-test-reference", dataset_hash="1" * 64,
            target_column="label", task_type="classification", use_case="test",
            status="completed", approval_status="pending", execution_status="completed",
            current_plan_version=1, execution_config={}, dataset_profile={},
        ))
        db.add(ExperimentPlan(
            plan_id=plan_id, experiment_id=experiment_id, version=1,
            plan_data={"schema_version": 1, **plan_schema.model_dump()},
            created_by="user",
        ))
        db.add(ExperimentPlan(
            plan_id=historical_plan_id, experiment_id=experiment_id, version=2,
            plan_data={"schema_version": 1, **plan_schema.model_dump()},
            created_by="user",
        ))
        runs = [
            ModelRun(
                run_id=run_id, experiment_id=experiment_id, plan_id=plan_id,
                run_type="candidate", training_scope="train", model_name=name,
                model_key=key, model_config={"depth": depth},
                preprocessing_config={"scale": True}, status="completed",
            )
            for run_id, name, key, depth in (
                (first_id, "Logistic Regression", "logistic_regression", 1),
                (second_id, "Decision Tree", "decision_tree", 2),
            )
        ]
        db.add_all(runs)
        db.add(ModelRun(
            run_id=uuid4(), experiment_id=experiment_id, plan_id=historical_plan_id,
            run_type="candidate", training_scope="train", model_name="Logistic Regression",
            model_key="logistic_regression_old_plan", model_config={},
            preprocessing_config={}, status="completed",
        ))
        db.add_all([
            RunMetric(run_id=first_id, metric_name="accuracy", metric_value=0.9, metric_scope="test"),
            RunMetric(run_id=second_id, metric_name="accuracy", metric_value=0.8, metric_scope="test"),
        ])
        db.flush()
        db.add(ModelRecommendation(
            recommendation_id=recommendation_id,
            experiment_id=experiment_id,
            plan_id=plan_id,
            status="completed",
            provider="test",
            llm_model="test-model",
            prompt_version="test-v1",
            output_schema_version=1,
            recommended_run_id=first_id,
            input_snapshot={
                "plan_id": str(plan_id), "evidence_hash": "test-evidence",
                "prompt_version": "test-v1", "output_schema_version": 1,
                "candidates": [
                    {"run_id": str(first_id), "accuracy": 0.9},
                    {"run_id": str(second_id), "accuracy": 0.8},
                ],
            },
            response_payload={},
        ))
        db.add_all([
            RecommendationCandidate(
                recommendation_id=recommendation_id, run_id=first_id,
                rank_position=1, metric_snapshot={"run_id": str(first_id), "accuracy": 0.9},
            ),
            RecommendationCandidate(
                recommendation_id=recommendation_id, run_id=second_id,
                rank_position=2, metric_snapshot={"run_id": str(second_id), "accuracy": 0.8},
            ),
        ])
        db.add_all([
            ModelRun(
                run_id=uuid4(), experiment_id=experiment_id, plan_id=plan_id,
                run_type="candidate", training_scope="train", model_name=name,
                model_key=key_name, model_config={}, preprocessing_config={},
                status=status,
            )
            for name, key_name, status in (
                ("Failed Candidate", "failed_candidate", "failed"),
                ("Incomplete Candidate", "incomplete_candidate", "completed"),
                ("Train Only Candidate", "train_only_candidate", "completed"),
            )
        ])
        db.flush()
        extras = db.scalars(select(ModelRun).where(
            ModelRun.experiment_id == experiment_id,
            ModelRun.model_key.in_(["train_only_candidate"]),
        )).all()
        db.add(RunMetric(
            run_id=extras[0].run_id, metric_name="accuracy",
            metric_value=1.0, metric_scope="train",
        ))

    key = uuid4()
    checkpoint = {
        "experiment_id": str(experiment_id), "current_plan_id": str(plan_id),
        "current_plan": plan_schema, "approval_status": "approved",
        "execution_status": "completed", "ranking_status": "completed",
        "advisor_status": "failed", "recommendation_id": None,
        "experiment_results": {"ranking": {"ranking": [
            {"run_id": str(first_id), "primary_metric_name": "accuracy", "primary_metric": 0.9},
            {"run_id": str(second_id), "primary_metric_name": "accuracy", "primary_metric": 0.8},
        ]}},
    }
    payload = {
        "experiment_id": experiment_id, "selected_run_id": first_id,
        "recommendation_id": None, "selection_source": "user",
        "selection_note": None, "idempotency_key": key, "revision": False,
    }
    def submit_same_request():
        with SessionLocal() as db:
            return recommendation_service.select_model(db, dict(payload), checkpoint)

    with ThreadPoolExecutor(max_workers=2) as executor:
        concurrent = list(executor.map(lambda _i: submit_same_request(), range(2)))
    first = concurrent[0]
    assert concurrent[1].selection_id == first.selection_id
    with SessionLocal() as db:
        replay = recommendation_service.select_model(db, dict(payload), checkpoint)
        assert replay.selection_id == first.selection_id
        assert first.decision_type == "selected_without_recommendation"
        with pytest.raises(PermissionError, match="different selection"):
            recommendation_service.select_model(db, {
                **payload, "selected_run_id": second_id,
            }, checkpoint)
        with pytest.raises(RuntimeError, match="revision=true"):
            recommendation_service.select_model(db, {
                **payload, "idempotency_key": uuid4(), "selected_run_id": second_id,
            }, checkpoint)
        revised = recommendation_service.select_model(db, {
            **payload, "idempotency_key": uuid4(), "selected_run_id": second_id,
            "revision": True,
        }, checkpoint)
        assert revised.revision_of_selection_id == first.selection_id
        historical = db.get(ModelSelection, first.selection_id)
        assert historical.is_current is False
        handoff = recommendation_service.get_selection_handoff(db, experiment_id)
        assert handoff["selected_run_id"] == second_id
        assert handoff["model_config"] == {"depth": 2}
        assert handoff["plan_id"] == plan_id

        advisor_checkpoint = {
            **checkpoint, "advisor_status": "completed",
            "recommendation_id": str(recommendation_id),
        }
        accepted = recommendation_service.select_model(db, {
            **payload, "selected_run_id": first_id, "recommendation_id": recommendation_id,
            "idempotency_key": uuid4(), "revision": True,
        }, advisor_checkpoint)
        assert accepted.decision_type == "accepted_recommendation"
        overridden = recommendation_service.select_model(db, {
            **payload, "selected_run_id": second_id, "recommendation_id": recommendation_id,
            "idempotency_key": uuid4(), "revision": True,
        }, advisor_checkpoint)
        assert overridden.decision_type == "overrode_recommendation"

        for model_key, msg in (
            ("failed_candidate", "successful candidate"),
            ("incomplete_candidate", "eligible ranked candidate"),
            ("train_only_candidate", "eligible ranked candidate"),
            ("logistic_regression_old_plan", "approved plan"),
        ):
            invalid = db.scalar(select(ModelRun).where(
                ModelRun.experiment_id == experiment_id,
                ModelRun.model_key == model_key,
            ))
            with pytest.raises(ValueError, match=msg):
                recommendation_service.select_model(db, {
                    **payload, "selected_run_id": invalid.run_id,
                    "idempotency_key": uuid4(), "revision": True,
                }, checkpoint)


def test_postgres_checkpoint_human_selection_pause_and_resume():
    pool = create_connection_pool()
    pool.open(wait=True)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    builder = StateGraph(ExperimentState)
    builder.add_node("selection_waiting", selection_waiting_node)
    builder.add_node("await_model_selection", await_model_selection_node)
    builder.add_edge(START, "selection_waiting")
    builder.add_edge("selection_waiting", "await_model_selection")
    builder.add_edge("await_model_selection", END)
    graph = builder.compile(checkpointer=checkpointer)
    thread_id = f"selection-checkpoint-{uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "experiment_id": str(uuid4()),
        "execution_status": "completed",
        "ranking_status": "completed",
        "advisor_status": "failed",
        "experiment_results": {"ranking": {"ranking": [{
            "run_id": str(uuid4()), "model_key": "candidate",
            "model_name": "Candidate", "rank_position": 1,
            "primary_metric_name": "accuracy", "primary_metric": 0.9,
            "evaluation_evidence": [{
                "metric_name": "accuracy", "metric_value": 0.9,
                "metric_scope": "test", "metric_details": None,
            }],
        }]}},
    }
    try:
        paused = graph.invoke(state, config=config)
        assert paused["selection_status"] == "waiting_for_selection"
        assert paused.get("__interrupt__")
        prompt = paused["__interrupt__"][0].value
        assert prompt["recommendation_id"] is None
        resumed = graph.invoke(Command(resume={
            "selection_id": str(uuid4()),
            "selected_run_id": prompt["candidates"][0]["run_id"],
            "recommendation_id": None,
            "decision_type": "selected_without_recommendation",
            "model_key": "candidate", "model_name": "Candidate",
            "model_config": {}, "preprocessing_config": {},
            "plan_id": str(uuid4()), "plan_version": 1,
        }), config=config)
        assert resumed["selection_status"] == "selected"
        assert resumed["execution_status"] == "completed"
        assert resumed["ranking_status"] == "completed"
    finally:
        checkpointer.delete_thread(thread_id)
        pool.close()


def test_postgres_advisor_failure_retry_idempotency_and_concurrency(
    monkeypatch, postgres_experiment_id
):
    experiment_id, plan_id = postgres_experiment_id, uuid4()
    profile = {"dataset_overview": {"rows": 40, "columns": 3}, "warnings": []}
    plan = ExperimentPlanSchema(
        task_type="classification",
        candidate_models=[
            "Logistic Regression", "Decision Tree", "Random Forest",
            "K-Nearest Neighbors",
        ],
        primary_metric="recall",
        secondary_metric="f1",
        reasoning="Recall is important for the stated objective.",
    )
    run_rows = []
    metric_rows = []
    for index, (name, recall, f1) in enumerate((
        ("Logistic Regression", 0.92, 0.88),
        ("Decision Tree", 0.81, 0.79),
    )):
        run_id = uuid4()
        run_rows.append(ModelRun(
            run_id=run_id,
            experiment_id=experiment_id,
            plan_id=plan_id,
            run_type="candidate",
            training_scope="train",
            model_name=name,
            model_key="logistic_regression" if index == 0 else "decision_tree",
            model_config={},
            preprocessing_config={},
            status="completed",
        ))
        metrics = {
            "accuracy": 0.9 - index * 0.05,
            "precision_weighted": 0.88 - index * 0.05,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "precision_macro": 0.87 - index * 0.05,
            "recall_macro": recall - 0.02,
            "f1_macro": f1 - 0.02,
        }
        details = {
            "class_metrics": {
                "0": {"precision": 0.9, "recall": 0.9, "f1_score": 0.9, "support": 20},
                "1": {"precision": 0.8, "recall": 0.8, "f1_score": 0.8, "support": 20},
            },
            "confusion_matrix": [[18, 2], [4, 16]],
            "class_labels": [0, 1],
        }
        metric_rows.extend(
            RunMetric(
                run_id=run_id,
                metric_name=metric_name,
                metric_value=value,
                metric_scope="test",
                metric_details=details if metric_name == "accuracy" else None,
            )
            for metric_name, value in metrics.items()
        )

    failed_run = ModelRun(
        run_id=uuid4(), experiment_id=experiment_id, plan_id=plan_id,
        run_type="candidate", training_scope="train", model_name="Random Forest",
        model_key="random_forest", model_config={}, preprocessing_config={}, status="failed",
    )
    incomplete_run_id = uuid4()
    incomplete_run = ModelRun(
        run_id=incomplete_run_id, experiment_id=experiment_id, plan_id=plan_id,
        run_type="candidate", training_scope="train", model_name="K-Nearest Neighbors",
        model_key="k_nearest_neighbors", model_config={}, preprocessing_config={}, status="completed",
    )
    metric_rows.extend(
        RunMetric(
            run_id=incomplete_run_id,
            metric_name=name,
            metric_value=value,
            metric_scope=("train" if name == "recall_weighted" else "test"),
            metric_details=None,
        )
        for name, value in {
            "accuracy": 0.95,
            "precision_weighted": 0.94,
            "recall_weighted": 0.99,
            "f1_weighted": 0.93,
            "precision_macro": 0.93,
            "recall_macro": 0.98,
            "f1_macro": 0.92,
        }.items()
    )
    historical_plan_id = uuid4()
    wrong_plan_run = ModelRun(
        run_id=uuid4(), experiment_id=experiment_id, plan_id=historical_plan_id,
        run_type="candidate", training_scope="train", model_name="Logistic Regression",
        model_key="logistic_regression", model_config={}, preprocessing_config={}, status="completed",
    )

    state = {
        "experiment_id": str(experiment_id),
        "current_plan_id": str(plan_id),
        "current_plan": plan,
        "plan_version": 1,
        "approval_status": "approved",
        "execution_status": "completed",
        "ranking_status": "completed",
        "task_type": "classification",
        "target_column": "outcome",
        "use_case": "Identify positive outcomes",
        "dataset_intelligence": profile,
        "experiment_results": {"ranking": {"ranking": [
            {"run_id": str(run_rows[0].run_id), "rank_position": 1},
            {"run_id": str(run_rows[1].run_id), "rank_position": 2},
        ]}},
    }

    with SessionLocal.begin() as db:
        db.add(Experiment(
            experiment_id=experiment_id,
            name="Advisor integration test",
            dataset_reference="test-only-reference",
            dataset_hash="0" * 64,
            target_column="outcome",
            task_type="classification",
            use_case=state["use_case"],
            status="completed",
            approval_status="pending",
            execution_status="completed",
            current_plan_version=1,
            execution_config={},
            dataset_profile={"schema_version": 1, **profile},
        ))
        db.add(ExperimentPlan(
            plan_id=plan_id,
            experiment_id=experiment_id,
            version=1,
            plan_data=plan.model_dump(mode="json"),
            created_by="user",
        ))
        db.add(ExperimentPlan(
            plan_id=historical_plan_id,
            experiment_id=experiment_id,
            version=2,
            plan_data=plan.model_dump(mode="json"),
            created_by="user",
            source_plan_id=plan_id,
        ))
        db.add_all([*run_rows, failed_run, incomplete_run, wrong_plan_run])
        db.add_all(metric_rows)

    audit_state = {
        **state,
        "user_feedback": {"action": "approve", "feedback": "Approved in test."},
    }
    record_approval_audit(audit_state, "approve")
    record_approval_audit(audit_state, "approve")
    with SessionLocal() as db:
        audit_count = db.scalar(
            select(func.count()).select_from(ApprovalDecision).where(
                ApprovalDecision.experiment_id == experiment_id
            )
        )
        assert audit_count == 1
        assert db.get(Experiment, experiment_id).approval_status == "pending"

    with SessionLocal() as db:
        evidence_check = build_advisor_evidence(db, state)
        assert [candidate.run_id for candidate in evidence_check.candidates] == [
            run_rows[0].run_id,
            run_rows[1].run_id,
        ]
        assert all(
            metric.metric_scope == "test"
            for candidate in evidence_check.candidates
            for metric in candidate.evaluation_metrics
        )
        invalid_plan_state = {**state, "current_plan_id": str(historical_plan_id)}
        with pytest.raises(ValueError, match="does not match the persisted plan"):
            build_advisor_evidence(db, invalid_plan_state)

    call_count = 0
    call_lock = threading.Lock()

    def success_response(evidence):
        analyses = []
        for candidate in evidence.candidates:
            ref = next(
                reference
                for reference in candidate.evidence_references
                if reference.endswith("#/metric_value")
                and str(candidate.evaluation_metrics[0].metric_id) in reference
            )
            analyses.append(CandidateAnalysis(
                run_id=candidate.run_id,
                strengths=[EvidenceObservation(
                    statement=f"{candidate.model_name} has a measured test result.",
                    evidence_references=[ref],
                )],
                weaknesses=[],
                hypotheses=[],
            ))
        return AdvisorResponse(
            output_schema_version=1,
            recommended_run_id=evidence.candidates[0].run_id,
            executive_summary=EvidenceObservation(
                statement="The first ranked candidate best fits the stated objective.",
                evidence_references=[evidence.candidates[0].evidence_references[0]],
            ),
            candidate_analyses=analyses,
            recommendation_rationale=[EvidenceObservation(
                statement="The recommendation follows the configured primary metric.",
                evidence_references=[evidence.candidates[0].evidence_references[0]],
            )],
            limitations=["The comparison uses only the held-out test split."],
        )

    def fail_once(_evidence):
        raise TimeoutError("provider timeout details are not persisted")

    monkeypatch.setattr(recommendation_service, "advise_experiment", fail_once)
    failed = recommendation_service.advise_from_workflow_state(state)
    assert failed.status == "failed"
    assert failed.recommended_run_id is None
    assert "provider timeout details" not in failed.error_message
    recommendation_id = failed.recommendation_id

    def retry(_evidence):
        with call_lock:
            nonlocal call_count
            call_count += 1
        return success_response(_evidence)

    monkeypatch.setattr(recommendation_service, "advise_experiment", retry)
    completed = recommendation_service.advise_from_workflow_state(state)
    assert completed.status == "completed"
    assert completed.recommendation_id == recommendation_id
    assert completed.recommended_run_id == run_rows[0].run_id

    monkeypatch.setattr(
        recommendation_service,
        "advise_experiment",
        lambda _evidence: (_ for _ in ()).throw(AssertionError("Completed result must be reused.")),
    )
    reused = recommendation_service.advise_from_workflow_state(state)
    assert reused.recommendation_id == recommendation_id
    assert reused.status == "completed"

    # A changed persisted profile changes the evidence identity. Concurrent
    # callers must create one new version and issue one provider request.
    changed_profile = {**profile, "dataset_overview": {"rows": 41, "columns": 3}}
    with SessionLocal.begin() as db:
        db.execute(
            update(Experiment)
            .where(Experiment.experiment_id == experiment_id)
            .values(dataset_profile={"schema_version": 1, **changed_profile})
        )
    changed_state = {**state, "dataset_intelligence": changed_profile}

    def slow_retry(evidence):
        with call_lock:
            nonlocal call_count
            call_count += 1
        time.sleep(0.2)
        return success_response(evidence)

    monkeypatch.setattr(recommendation_service, "advise_experiment", slow_retry)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = list(executor.map(
            recommendation_service.advise_from_workflow_state,
            [changed_state, changed_state],
        ))

    assert first.recommendation_id == second.recommendation_id
    assert first.recommendation_id != recommendation_id
    assert call_count == 2  # one failed-then-retried call, one concurrent winner
    assert {first.status, second.status}.issubset({"running", "completed"})

    with SessionLocal() as db:
        recommendations = list(db.scalars(
            select(ModelRecommendation).where(
                ModelRecommendation.experiment_id == experiment_id
            )
        ))
        candidate_count = db.scalar(
            select(RecommendationCandidate.candidate_id)
            .where(RecommendationCandidate.recommendation_id == recommendation_id)
        )
        assert len(recommendations) == 2
        assert candidate_count is not None

    # Verify direct Advisor-stage checkpoint execution and retry with the live
    # PostgreSQL checkpointer. A changed evidence identity exercises failure
    # persistence followed by resume from the same completed execution state.
    pool = create_connection_pool()
    pool.open(wait=True)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    graph = build_experiment_graph(checkpointer=checkpointer)
    thread_id = f"advisor-test-{uuid4()}"
    graph_config = {"configurable": {"thread_id": thread_id}}
    try:
        graph.update_state(graph_config, changed_state, as_node="advisor")
        checkpoint_result = graph.invoke(
            Command(update=changed_state, goto="advisor"),
            config=graph_config,
        )
        assert checkpoint_result["advisor_status"] == "completed"
        assert checkpoint_result["execution_status"] == "completed"
        assert checkpoint_result["ranking_status"] == "completed"
        saved_state = graph.get_state(graph_config).values
        assert saved_state["recommendation_id"] == str(first.recommendation_id)

        interrupted_profile = {
            **profile,
            "dataset_overview": {"rows": 42, "columns": 3},
        }
        with SessionLocal.begin() as db:
            db.execute(
                update(Experiment)
                .where(Experiment.experiment_id == experiment_id)
                .values(dataset_profile={"schema_version": 1, **interrupted_profile})
            )
        interrupted_state = {**changed_state, "dataset_intelligence": interrupted_profile}
        graph.update_state(graph_config, interrupted_state, as_node="advisor")
        monkeypatch.setattr(recommendation_service, "advise_experiment", fail_once)
        failed_checkpoint = graph.invoke(
            Command(update=interrupted_state, goto="advisor"),
            config=graph_config,
        )
        assert failed_checkpoint["advisor_status"] == "failed"
        assert failed_checkpoint["execution_status"] == "completed"
        assert failed_checkpoint["ranking_status"] == "completed"

        monkeypatch.setattr(recommendation_service, "advise_experiment", success_response)
        resumed_checkpoint = graph.invoke(
            Command(update={"advisor_status": "pending"}, goto="advisor"),
            config=graph_config,
        )
        assert resumed_checkpoint["advisor_status"] == "completed"
        assert resumed_checkpoint["execution_status"] == "completed"
        assert resumed_checkpoint["ranking_status"] == "completed"
    finally:
        checkpointer.delete_thread(thread_id)
        pool.close()

