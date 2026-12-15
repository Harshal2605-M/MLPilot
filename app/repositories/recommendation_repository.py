
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.model_artifact import ModelArtifact
from app.models.model_recommendation import ModelRecommendation
from app.models.model_selection import ModelSelection
from app.models.recommendation_candidate import RecommendationCandidate

# ---------------------------------------------------------
# RECOMMENDATIONS
# ---------------------------------------------------------

def create_recommendation(
    db: Session,
    recommendation_data: dict,
) -> ModelRecommendation:
    """Create and persist a model recommendation."""

    recommendation = ModelRecommendation(**recommendation_data)

    db.add(recommendation)
    db.flush()

    return recommendation


def get_recommendation_by_id(
    db: Session,
    recommendation_id: UUID,
) -> ModelRecommendation | None:
    """Retrieve a recommendation by its UUID."""

    statement = select(ModelRecommendation).where(
        ModelRecommendation.recommendation_id == recommendation_id
    )

    return db.scalar(statement)


def update_recommendation(
    db: Session,
    recommendation: ModelRecommendation,
    values: dict,
) -> ModelRecommendation:
    """Apply Advisor lifecycle fields within the caller's transaction."""
    allowed = {
        "status", "recommended_run_id", "reasoning_summary", "input_snapshot",
        "response_payload", "error_message", "completed_at", "attempt_token",
        "lease_expires_at",
    }
    invalid = set(values) - allowed
    if invalid:
        raise ValueError(f"Invalid recommendation update fields: {sorted(invalid)}")
    for name, value in values.items():
        setattr(recommendation, name, value)
    db.flush()
    return recommendation


def update_candidate_explanations(
    db: Session,
    recommendation_id: UUID,
    explanations: dict[UUID, str],
) -> None:
    candidates = get_candidates_by_recommendation(db, recommendation_id)
    for candidate in candidates:
        candidate.llm_explanation = explanations.get(candidate.run_id)
    db.flush()


def list_recommendations_by_experiment(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
) -> list[ModelRecommendation]:
    """Retrieve recommendations for an experiment."""

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = (
        select(ModelRecommendation)
        .where(ModelRecommendation.experiment_id == experiment_id)
        .order_by(ModelRecommendation.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_recommendations_by_experiment(db: Session, experiment_id: UUID) -> int:
    statement = select(func.count()).select_from(ModelRecommendation).where(
        ModelRecommendation.experiment_id == experiment_id
    )
    return db.scalar(statement) or 0


# ---------------------------------------------------------
# RECOMMENDATION CANDIDATES
# ---------------------------------------------------------

def create_candidates(
    db: Session,
    recommendation_id: UUID,
    candidates: list[dict],
) -> list[RecommendationCandidate]:
    """
    Create ranked candidates for a recommendation.

    Each candidate must contain:
    run_id, rank_position, metric_snapshot.

    The caller manages the transaction.
    """

    candidate_records = [
        RecommendationCandidate(
            recommendation_id=recommendation_id,
            **candidate_data,
        )
        for candidate_data in candidates
    ]

    db.add_all(candidate_records)
    db.flush()

    return candidate_records


def get_candidates_by_recommendation(
    db: Session,
    recommendation_id: UUID,
) -> list[RecommendationCandidate]:
    """Retrieve candidates in their ranking order."""

    statement = (
        select(RecommendationCandidate)
        .where(
            RecommendationCandidate.recommendation_id
            == recommendation_id
        )
        .order_by(RecommendationCandidate.rank_position.asc())
    )

    return list(db.scalars(statement).all())


# ---------------------------------------------------------
# MODEL SELECTIONS
# ---------------------------------------------------------

def create_selection(
    db: Session,
    selection_data: dict,
) -> ModelSelection:
    """
    Create a new current model selection.

    Deactivates the previous current selection first.
    The caller manages the transaction.
    """

    experiment_id = selection_data["experiment_id"]

    deactivate_statement = (
        update(ModelSelection)
        .where(
            ModelSelection.experiment_id == experiment_id,
            ModelSelection.is_current.is_(True),
        )
        .values(is_current=False)
    )

    db.execute(deactivate_statement)
    db.flush()

    selection = ModelSelection(
        **selection_data,
        is_current=True,
    )

    db.add(selection)
    db.flush()

    return selection


def get_selection_by_idempotency_key(
    db: Session, experiment_id: UUID, idempotency_key: UUID
) -> ModelSelection | None:
    statement = select(ModelSelection).where(
        ModelSelection.experiment_id == experiment_id,
        ModelSelection.idempotency_key == idempotency_key,
    )
    return db.scalar(statement)


def get_current_selection(
    db: Session,
    experiment_id: UUID,
) -> ModelSelection | None:
    """Retrieve the current model selection for an experiment."""

    statement = select(ModelSelection).where(
        ModelSelection.experiment_id == experiment_id,
        ModelSelection.is_current.is_(True),
    )

    return db.scalar(statement)


def list_selections_by_experiment(
    db: Session,
    experiment_id: UUID,
    limit: int = 50,
    offset: int = 0,
) -> list[ModelSelection]:
    """Retrieve selection history for an experiment."""

    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = (
        select(ModelSelection)
        .where(ModelSelection.experiment_id == experiment_id)
        .order_by(ModelSelection.selected_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def count_selections_by_experiment(db: Session, experiment_id: UUID) -> int:
    statement = select(func.count()).select_from(ModelSelection).where(
        ModelSelection.experiment_id == experiment_id
    )
    return db.scalar(statement) or 0


def list_artifacts_by_experiment(db: Session, experiment_id: UUID) -> list[ModelArtifact]:
    statement = (
        select(ModelArtifact)
        .where(ModelArtifact.experiment_id == experiment_id)
        .order_by(ModelArtifact.created_at.desc())
    )
    return list(db.scalars(statement).all())


def get_artifact_by_id(db: Session, artifact_id: UUID) -> ModelArtifact | None:
    return db.get(ModelArtifact, artifact_id)


def get_artifact_by_selection(
    db: Session, selection_id: UUID
) -> ModelArtifact | None:
    statement = select(ModelArtifact).where(ModelArtifact.selection_id == selection_id)
    return db.scalar(statement)


def get_artifact_by_experiment(
    db: Session, experiment_id: UUID, selection_id: UUID
) -> ModelArtifact | None:
    statement = select(ModelArtifact).where(
        ModelArtifact.experiment_id == experiment_id,
        ModelArtifact.selection_id == selection_id,
    )
    return db.scalar(statement)


def create_artifact(db: Session, artifact_data: dict) -> ModelArtifact:
    artifact = ModelArtifact(**artifact_data)
    db.add(artifact)
    db.flush()
    return artifact
