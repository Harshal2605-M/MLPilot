
import hashlib
import json
import threading
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy import text, update
from sqlalchemy.orm import Session

from app.agent.experiment_advisor import (
    OUTPUT_SCHEMA_VERSION,
    PROMPT_VERSION,
    advise_experiment,
)
from app.config import settings
from app.db.session import SessionLocal
from app.models.model_recommendation import ModelRecommendation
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


def select_model(
    db: Session,
    selection_data: dict,
):
    """
    Save the user's model selection.

    If a recommendation is supplied, the selected run
    must belong to that recommendation's candidates.

    Previous current selection is deactivated in the
    same transaction.
    """

    try:
        recommendation_id = selection_data.get(
            "recommendation_id"
        )

        experiment_id = selection_data["experiment_id"]
        selected_run_id = selection_data["selected_run_id"]
        selected_run = execution_repository.get_run_by_id(db, selected_run_id)
        if selected_run is None:
            raise ValueError("Selected run does not exist.")
        if selected_run.experiment_id != experiment_id:
            raise ValueError("Selected run does not belong to the experiment.")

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

            if selected_run_id not in candidate_run_ids:
                raise ValueError(
                    "Selected run must belong to the "
                    "specified recommendation."
                )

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
