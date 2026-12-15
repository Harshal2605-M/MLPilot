
import hashlib
import json
import math
import threading
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from app.agent.experiment_advisor import (
    OUTPUT_SCHEMA_VERSION,
    PROMPT_VERSION,
    advise_experiment,
)
from app.config import settings
from app.db.session import SessionLocal
from app.ml.ranking import METRIC_MAPPING
from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan
from app.models.model_recommendation import ModelRecommendation
from app.models.run_metric import RunMetric
from app.repositories import execution_repository, recommendation_repository
from app.schemas.advisor_input import AdvisorEvidenceInput
from app.services.advisor_evidence_service import (
    build_advisor_evidence,
    validate_advisor_response,
)

ADVISOR_LEASE_DURATION = timedelta(minutes=5)
ADVISOR_LEASE_HEARTBEAT_SECONDS = 30


def create_recommendation(
    db: Session,
    recommendation_data: dict,
    candidates: list[dict],
):
    """
    Create a recommendation and its ranked candidates
    in a single database transaction.
    """

    try:
        recommendation = (
            recommendation_repository.create_recommendation(
                db,
                recommendation_data,
            )
        )

        candidate_records = (
            recommendation_repository.create_candidates(
                db,
                recommendation.recommendation_id,
                candidates,
            )
        )

        # The recommended run must belong to the persisted candidates.
        recommended_run_id = recommendation.recommended_run_id

        if recommended_run_id is not None:
            candidate_run_ids = {
                candidate.run_id
                for candidate in candidate_records
            }

            if recommended_run_id not in candidate_run_ids:
                raise ValueError(
                    "Recommended run must be one of the "
                    "persisted recommendation candidates."
                )

        db.commit()
        db.refresh(recommendation)

        return recommendation

    except Exception:
        db.rollback()
        raise


def recommendation_identity(evidence) -> tuple[UUID, str]:
    """Return a stable identity for canonical evidence and contract versions."""
    canonical = {
        "evidence": evidence.model_dump(mode="json"),
        "prompt_version": PROMPT_VERSION,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return uuid5(NAMESPACE_URL, f"mlpilot:advisor:{digest}"), digest


def advise_from_workflow_state(state: dict):
    """Run or reuse an idempotent Advisor recommendation from persisted evidence.

    A short transaction-level advisory lock protects record creation/claiming.
    A tokenized lease is renewed in a separate short transaction while the
    provider runs, so no database lock or transaction remains open during the
    LLM request. Process interruption stops heartbeats and makes the lease
    recoverable after its expiry.
    """
    db = SessionLocal()
    try:
        evidence = build_advisor_evidence(db, state)
        recommendation_id, evidence_hash = recommendation_identity(evidence)
        lock_key = _advisory_lock_key(recommendation_id)
        # The xact-scoped lock is released by the commit below, before any LLM call.
        db.execute(text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": lock_key})
        recommendation = recommendation_repository.get_recommendation_by_id(
            db, recommendation_id
        )
        if recommendation is not None and recommendation.status == "completed":
            db.commit()
            return recommendation

        now = datetime.now(UTC)
        if (
            recommendation is not None
            and recommendation.status == "running"
            and recommendation.lease_expires_at is not None
            and recommendation.lease_expires_at > now
        ):
            db.commit()
            return recommendation

        attempt_token = uuid4()
        snapshot = evidence.model_dump(mode="json")
        snapshot["evidence_hash"] = evidence_hash
        snapshot["prompt_version"] = PROMPT_VERSION
        snapshot["output_schema_version"] = OUTPUT_SCHEMA_VERSION
        candidate_rows = [
            {
                "run_id": candidate.run_id,
                "rank_position": candidate.rank_position,
                "metric_snapshot": candidate.model_dump(mode="json"),
            }
            for candidate in evidence.candidates
        ]
        if recommendation is None:
            recommendation = recommendation_repository.create_recommendation(
                db,
                {
                    "recommendation_id": recommendation_id,
                    "experiment_id": evidence.experiment_id,
                    "plan_id": evidence.plan_id,
                    "status": "running",
                    "provider": "groq",
                    "llm_model": settings.groq_model,
                    "prompt_version": PROMPT_VERSION,
                    "output_schema_version": OUTPUT_SCHEMA_VERSION,
                    "recommended_run_id": None,
                    "input_snapshot": snapshot,
                    "response_payload": None,
                    "error_message": None,
                    "completed_at": None,
                    "attempt_token": attempt_token,
                    "lease_expires_at": now + ADVISOR_LEASE_DURATION,
                },
            )
            recommendation_repository.create_candidates(
                db, recommendation_id, candidate_rows
            )
        else:
            recommendation_repository.update_recommendation(
                db,
                recommendation,
                {
                    "status": "running",
                    "recommended_run_id": None,
                    "reasoning_summary": None,
                    "input_snapshot": snapshot,
                    "response_payload": None,
                    "error_message": None,
                    "completed_at": None,
                    "attempt_token": attempt_token,
                    "lease_expires_at": now + ADVISOR_LEASE_DURATION,
                },
            )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    heartbeat = _start_lease_heartbeat(recommendation_id, attempt_token)
    try:
        try:
            response = advise_experiment(evidence)
            validate_advisor_response(evidence, response)
        except Exception as exc:  # noqa: BLE001 - provider and parser failures are isolated from execution
            heartbeat.stop()
            return _finish_failed_attempt(
                recommendation_id, attempt_token, type(exc).__name__
            )
        heartbeat.stop()
        return _finish_successful_attempt(
            recommendation_id, attempt_token, response
        )
    finally:
        heartbeat.stop()


def _advisory_lock_key(recommendation_id: UUID) -> int:
    value = int.from_bytes(recommendation_id.bytes[:8], "big", signed=False)
    return value - (1 << 64) if value >= (1 << 63) else value


class _LeaseHeartbeat:
    def __init__(self, stop_event: threading.Event, thread: threading.Thread):
        self._stop_event = stop_event
        self._thread = thread

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=2)


def _start_lease_heartbeat(
    recommendation_id: UUID, attempt_token: UUID
) -> _LeaseHeartbeat:
    stop_event = threading.Event()

    def heartbeat_loop():
        while not stop_event.wait(ADVISOR_LEASE_HEARTBEAT_SECONDS):
            try:
                with SessionLocal.begin() as db:
                    db.execute(
                        update(ModelRecommendation)
                        .where(
                            ModelRecommendation.recommendation_id == recommendation_id,
                            ModelRecommendation.attempt_token == attempt_token,
                            ModelRecommendation.status == "running",
                        )
                        .values(lease_expires_at=datetime.now(UTC) + ADVISOR_LEASE_DURATION)
                    )
            except Exception:  # noqa: BLE001 - heartbeat DB errors stop renewal
                # The attempt token still prevents an expired worker from saving
                # over a replacement attempt if its lease cannot be renewed.
                stop_event.set()

    thread = threading.Thread(target=heartbeat_loop, daemon=True)
    thread.start()
    return _LeaseHeartbeat(stop_event, thread)


def _finish_failed_attempt(
    recommendation_id: UUID, attempt_token: UUID, error_type: str
):
    with SessionLocal.begin() as db:
        result = db.execute(
            update(ModelRecommendation)
            .where(
                ModelRecommendation.recommendation_id == recommendation_id,
                ModelRecommendation.attempt_token == attempt_token,
                ModelRecommendation.status == "running",
            )
            .values(
                status="failed",
                recommended_run_id=None,
                error_message=f"Advisor failed ({error_type}).",
                completed_at=datetime.now(UTC),
                attempt_token=None,
                lease_expires_at=None,
            )
            .returning(ModelRecommendation.recommendation_id)
        )
        if result.scalar_one_or_none() is None:
            raise RuntimeError("Advisor attempt lease was lost before failure persistence.")
        recommendation = recommendation_repository.get_recommendation_by_id(
            db, recommendation_id
        )
    return recommendation


def _finish_successful_attempt(
    recommendation_id: UUID, attempt_token: UUID, response
):
    with SessionLocal.begin() as db:
        result = db.execute(
            update(ModelRecommendation)
            .where(
                ModelRecommendation.recommendation_id == recommendation_id,
                ModelRecommendation.attempt_token == attempt_token,
                ModelRecommendation.status == "running",
            )
            .values(
                status="completed",
                recommended_run_id=response.recommended_run_id,
                reasoning_summary=response.executive_summary.statement,
                response_payload=response.model_dump(mode="json"),
                error_message=None,
                completed_at=datetime.now(UTC),
                attempt_token=None,
                lease_expires_at=None,
            )
            .returning(ModelRecommendation.recommendation_id)
        )
        if result.scalar_one_or_none() is None:
            raise RuntimeError("Advisor attempt lease was lost before result persistence.")
        recommendation_repository.update_candidate_explanations(
            db,
            recommendation_id,
            {
                analysis.run_id: _candidate_explanation(analysis)
                for analysis in response.candidate_analyses
            },
        )
        recommendation = recommendation_repository.get_recommendation_by_id(
            db, recommendation_id
        )
    return recommendation


def _candidate_explanation(analysis) -> str:
    parts: list[str] = []
    for label, observations in (
        ("Strength", analysis.strengths),
        ("Weakness", analysis.weaknesses),
    ):
        parts.extend(
            f"{label}: {item.statement} [evidence: {', '.join(item.evidence_references)}]"
            for item in observations
        )
    parts.extend(f"Hypothesis: {item.statement}" for item in analysis.hypotheses)
    return "\n".join(parts)


def get_recommendation(
    db: Session,
    recommendation_id: UUID,
):
    """Retrieve a recommendation by its UUID."""

    return recommendation_repository.get_recommendation_by_id(
        db,
        recommendation_id,
    )


def get_recommendation_details(db: Session, recommendation_id: UUID):
    recommendation = get_recommendation(db, recommendation_id)
    if recommendation is None:
        return None
    candidates = get_recommendation_candidates(db, recommendation_id)
    recommended_model = (
        execution_repository.get_run_by_id(db, recommendation.recommended_run_id)
        if recommendation.recommended_run_id is not None
        else None
    )
    return recommendation, recommended_model, candidates


def public_advisor_evidence_snapshot(recommendation) -> dict | None:
    """Return only a validated M5.8.4 evidence contract for recommendation detail."""
    snapshot = getattr(recommendation, "input_snapshot", None)
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
        return None
    payload = {
        field_name: snapshot[field_name]
        for field_name in AdvisorEvidenceInput.model_fields
        if field_name in snapshot
    }
    try:
        return AdvisorEvidenceInput.model_validate(payload).model_dump(mode="json")
    except Exception:  # noqa: BLE001 - unrecognized legacy snapshots remain hidden
        return None


def list_experiment_recommendations(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
):
    """Retrieve recommendation history for an experiment."""

    return (
        recommendation_repository
        .list_recommendations_by_experiment(
            db,
            experiment_id,
            limit=limit,
            offset=offset,
        )
    )


def count_experiment_recommendations(db: Session, experiment_id: UUID):
    return recommendation_repository.count_recommendations_by_experiment(
        db, experiment_id
    )


def get_recommendation_candidates(
    db: Session,
    recommendation_id: UUID,
):
    """Retrieve ranked candidates for a recommendation."""

    return (
        recommendation_repository
        .get_candidates_by_recommendation(
            db,
            recommendation_id,
        )
    )


def _eligible_persisted_candidate_ids(
    db: Session,
    experiment_id: UUID,
    plan: ExperimentPlan,
    ranked_candidates: list[dict],
) -> set[UUID]:
    """Verify the completed checkpoint ranking against persisted run evidence."""
    configured_metric = plan.plan_data.get("primary_metric")
    primary_name = (
        METRIC_MAPPING.get(configured_metric)
        if isinstance(configured_metric, str) else None
    )
    if primary_name is None:
        raise ValueError("Approved plan has no supported primary metric.")
    rows = ranked_candidates[:3]
    run_ids = [UUID(str(row["run_id"])) for row in rows]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Checkpoint ranking contains duplicate run IDs.")
    runs = [execution_repository.get_run_by_id(db, run_id) for run_id in run_ids]
    metrics = execution_repository.get_metrics_by_runs(db, run_ids)
    metrics_by_run: dict[UUID, list[RunMetric]] = {}
    for metric in metrics:
        metrics_by_run.setdefault(metric.run_id, []).append(metric)
    eligible: set[UUID] = set()
    for ranked, run in zip(rows, runs, strict=True):
        if (
            run is None
            or run.experiment_id != experiment_id
            or run.plan_id != plan.plan_id
            or run.run_type != "candidate"
            or run.status != "completed"
            or ranked.get("primary_metric_name") != primary_name
        ):
            continue
        primary = next((
            metric for metric in metrics_by_run.get(run.run_id, [])
            if metric.metric_name == primary_name and metric.metric_scope == "test"
        ), None)
        value = ranked.get("primary_metric")
        if (
            primary is not None
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and math.isclose(primary.metric_value, float(value), rel_tol=1e-12, abs_tol=1e-12)
        ):
            eligible.add(run.run_id)
    return eligible


def select_model(
    db: Session,
    selection_data: dict,
    checkpoint_state: dict | None = None,
):
    """Validate and persist a human selection atomically and idempotently."""
    try:
        experiment_id = selection_data["experiment_id"]
        selected_run_id = selection_data["selected_run_id"]
        initial_run = execution_repository.get_run_by_id(db, selected_run_id)
        if initial_run is None:
            raise LookupError("Selected run does not exist.")
        if initial_run.experiment_id != experiment_id:
            raise ValueError("Selected run does not belong to the experiment.")
        key = selection_data["idempotency_key"]
        if checkpoint_state is None:
            raise ValueError("Workflow checkpoint is required for model selection.")
        experiment = db.scalar(
            select(Experiment)
            .where(Experiment.experiment_id == experiment_id)
            .with_for_update()
        )
        if experiment is None:
            raise LookupError("Experiment not found.")

        existing = recommendation_repository.get_selection_by_idempotency_key(
            db, experiment_id, key
        )
        if existing is not None:
            same = (
                existing.selected_run_id == selected_run_id
                and existing.recommendation_id == selection_data.get("recommendation_id")
                and existing.selection_source == selection_data["selection_source"]
                and existing.selection_note == selection_data.get("selection_note")
                and bool(existing.revision_of_selection_id) == bool(selection_data.get("revision"))
            )
            if not same:
                raise PermissionError("Idempotency key was already used for a different selection.")
            return existing

        selected_run = execution_repository.get_run_by_id(db, selected_run_id)
        if selected_run is None:
            raise LookupError("Selected run does not exist.")
        if selected_run.experiment_id != experiment_id:
            raise ValueError("Selected run does not belong to the experiment.")

        if checkpoint_state is None and experiment.approval_status != "approved":
            raise ValueError("Approved workflow checkpoint is required for selection.")
        if checkpoint_state and (
            checkpoint_state.get("approval_status") != "approved"
            or checkpoint_state.get("execution_status") != "completed"
            or checkpoint_state.get("ranking_status") != "completed"
        ):
            raise ValueError("Workflow is not ready for human model selection.")
        plan = db.scalar(select(ExperimentPlan).where(
            ExperimentPlan.experiment_id == experiment_id,
            ExperimentPlan.version == experiment.current_plan_version,
        ))
        if plan is None or selected_run.plan_id != plan.plan_id:
            raise ValueError("Selected run does not belong to the approved plan.")
        if checkpoint_state:
            if str(checkpoint_state.get("experiment_id")) != str(experiment_id):
                raise ValueError("Workflow checkpoint does not match the experiment.")
            if str(checkpoint_state.get("current_plan_id")) != str(plan.plan_id):
                raise ValueError("Workflow checkpoint plan does not match the approved plan.")
            checkpoint_plan = checkpoint_state.get("current_plan")
            if checkpoint_plan is not None:
                checkpoint_data = (
                    checkpoint_plan.model_dump()
                    if hasattr(checkpoint_plan, "model_dump") else dict(checkpoint_plan)
                )
                persisted_data = dict(plan.plan_data)
                persisted_data.pop("schema_version", None)
                if checkpoint_data != persisted_data:
                    raise ValueError("Workflow checkpoint plan differs from the immutable approved plan.")
        if selected_run.run_type != "candidate" or selected_run.status != "completed":
            raise ValueError("Selected run is not a successful candidate run.")

        try:
            ranking = (checkpoint_state.get("experiment_results") or {}).get("ranking") or {}
            ranked_candidates = ranking.get("ranking")
            if not isinstance(ranked_candidates, list) or not ranked_candidates:
                raise ValueError("Checkpoint contains no eligible ranked candidates.")
            eligible_ids = _eligible_persisted_candidate_ids(
                db, experiment_id, plan, ranked_candidates
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("Approved plan ranking evidence is invalid.") from exc
        if selected_run_id not in eligible_ids:
            raise ValueError("Selected run is not an eligible ranked candidate.")

        recommendation_id = selection_data.get("recommendation_id")
        recommendation = None
        decision_type = "selected_without_recommendation"
        if checkpoint_state:
            checkpoint_recommendation_id = checkpoint_state.get("recommendation_id")
            if checkpoint_state.get("advisor_status") == "completed":
                if not recommendation_id or str(recommendation_id) != str(checkpoint_recommendation_id):
                    raise ValueError("Completed Advisor recommendation ID is required.")
            elif recommendation_id is not None:
                raise ValueError("Recommendation cannot be supplied when Advisor did not complete.")

        if recommendation_id is not None:
            recommendation = (
                recommendation_repository
                .get_recommendation_by_id(
                    db,
                    recommendation_id,
                )
            )

            if recommendation is None:
                raise ValueError(
                    "Recommendation does not exist."
                )
            if recommendation.experiment_id != experiment_id:
                raise ValueError(
                    "Recommendation does not belong to the experiment."
                )
            if recommendation.plan_id != plan.plan_id or recommendation.status != "completed":
                raise ValueError("Recommendation is not completed for the approved plan.")
            snapshot = recommendation.input_snapshot or {}
            if str(snapshot.get("plan_id")) != str(plan.plan_id):
                raise ValueError("Recommendation evidence does not match the approved plan.")
            if (
                snapshot.get("prompt_version") != recommendation.prompt_version
                or snapshot.get("output_schema_version") != recommendation.output_schema_version
            ):
                raise ValueError("Recommendation evidence version does not match its record.")
            evidence_rows = snapshot.get("candidates")
            if not isinstance(evidence_rows, list):
                raise ValueError("Recommendation evidence snapshot is incomplete.")
            try:
                evidence_by_run = {UUID(str(row["run_id"])): row for row in evidence_rows}
            except (TypeError, KeyError, ValueError):
                raise ValueError("Recommendation evidence snapshot is incomplete.") from None

            candidates = (
                recommendation_repository
                .get_candidates_by_recommendation(
                    db,
                    recommendation_id,
                )
            )

            candidate_run_ids = {
                candidate.run_id
                for candidate in candidates
            }
            if not candidate_run_ids or not candidate_run_ids.issubset(eligible_ids):
                raise ValueError("Recommendation candidate evidence is not eligible.")
            candidate_snapshots = {candidate.run_id: candidate.metric_snapshot for candidate in candidates}
            if (
                not snapshot.get("evidence_hash")
                or set(evidence_by_run) != candidate_run_ids
                or any(evidence_by_run[run_id] != candidate_snapshots[run_id] for run_id in candidate_run_ids)
            ):
                raise ValueError("Recommendation evidence does not match its persisted candidates.")

            if selected_run_id not in candidate_run_ids:
                raise ValueError(
                    "Selected run must belong to the "
                    "specified recommendation."
                )

            if recommendation.recommended_run_id is None:
                raise ValueError("Completed recommendation has no recommended candidate.")
            if recommendation.recommended_run_id not in candidate_run_ids:
                raise ValueError("Recommended run is outside the recommendation candidate set.")
            decision_type = (
                "accepted_recommendation"
                if selected_run_id == recommendation.recommended_run_id
                else "overrode_recommendation"
            )

        current = recommendation_repository.get_current_selection(db, experiment_id)
        if current is not None and not selection_data.get("revision"):
            raise RuntimeError("A current selection exists; set revision=true to change it.")
        if current is None and selection_data.get("revision"):
            raise ValueError("Cannot revise when no current selection exists.")
        if execution_repository.get_latest_final_run(db, experiment_id) is not None:
            raise RuntimeError("Selection is locked because final retraining has started.")

        selection_data.pop("revision", None)
        selection_data["decision_type"] = decision_type
        selection_data["revision_of_selection_id"] = current.selection_id if current else None

        selection = recommendation_repository.create_selection(
            db,
            selection_data,
        )

        db.commit()
        db.refresh(selection)

        return selection

    except Exception:
        db.rollback()
        raise


def get_current_model_selection(
    db: Session,
    experiment_id: UUID,
):
    """Retrieve the current selected model for an experiment."""

    return recommendation_repository.get_current_selection(
        db,
        experiment_id,
    )


def list_model_selections(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
):
    """Retrieve model selection history."""

    return (
        recommendation_repository
        .list_selections_by_experiment(
            db,
            experiment_id,
            limit=limit,
            offset=offset,
        )
    )


def count_model_selections(db: Session, experiment_id: UUID):
    return recommendation_repository.count_selections_by_experiment(
        db, experiment_id
    )


def get_selection_handoff(db: Session, experiment_id: UUID) -> dict | None:
    """Return trusted persisted inputs for M5.10; never retrains or serializes."""
    selection = recommendation_repository.get_current_selection(db, experiment_id)
    if selection is None:
        return None
    experiment = db.get(Experiment, experiment_id)
    run = execution_repository.get_run_by_id(db, selection.selected_run_id)
    if experiment is None or run is None or run.experiment_id != experiment_id:
        raise ValueError("Persisted selection ownership is invalid.")
    plan = db.get(ExperimentPlan, run.plan_id)
    if (
        plan is None or plan.experiment_id != experiment_id
        or plan.version != experiment.current_plan_version
        or run.run_type != "candidate" or run.status != "completed"
    ):
        raise ValueError("Persisted selection is not associated with the approved plan.")
    if run.model_name not in plan.plan_data.get("candidate_models", []):
        raise ValueError("Selected model is outside the approved plan candidates.")
    try:
        configured_metric = plan.plan_data.get("primary_metric")
        primary_name = (
            METRIC_MAPPING.get(configured_metric)
            if isinstance(configured_metric, str) else None
        )
        metrics = execution_repository.get_metrics_by_run(db, run.run_id)
        if primary_name is None or not any(
            metric.metric_name == primary_name
            and metric.metric_scope == "test"
            and math.isfinite(metric.metric_value)
            for metric in metrics
        ):
            raise ValueError("Selected run lacks valid persisted primary test metrics.")
    except (KeyError, TypeError) as exc:
        raise ValueError("Approved plan ranking evidence is invalid.") from exc
    return {
        "experiment_id": experiment_id,
        "selection_id": selection.selection_id,
        "selected_run_id": run.run_id,
        "model_key": run.model_key,
        "model_name": run.model_name,
        "model_config": run.model_config,
        "preprocessing_config": run.preprocessing_config,
        "task_type": experiment.task_type,
        "target_column": experiment.target_column,
        "dataset_reference": experiment.dataset_reference,
        "dataset_hash": experiment.dataset_hash,
        "plan_id": plan.plan_id,
        "plan_version": plan.version,
    }
