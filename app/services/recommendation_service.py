
from uuid import UUID

from sqlalchemy.orm import Session

from app.repositories import recommendation_repository
from app.repositories import execution_repository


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
