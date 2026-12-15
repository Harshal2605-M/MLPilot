from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.experiment_history import (
    ExperimentHistoryResponse,
    ExperimentPlanHistoryResponse,
)
from app.schemas.execution_history import ModelRunHistoryResponse
from app.schemas.experiment_dashboard import ExperimentDashboardResponse
from app.schemas.model_comparison import ExperimentComparisonResponse
from app.schemas.recommendation_api import (
    RecommendationDetailResponse,
    RecommendationHistoryResponse,
    SelectionHistoryResponse,
    SelectionItem,
    SelectionRequest,
)
from app.services import execution_service
from app.services import experiment_service
from app.services import recommendation_service
from app.services import dashboard_service


router = APIRouter()


def require_experiment(db: Session, experiment_id: UUID):
    experiment = experiment_service.get_experiment(db, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return experiment


@router.get("/experiments", response_model=ExperimentHistoryResponse)
def list_experiment_history(
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: str | None = None,
    task_type: str | None = None,
    approval_status: str | None = None,
    execution_status: str | None = None,
):
    filters = {
        "status": status,
        "task_type": task_type,
        "approval_status": approval_status,
        "execution_status": execution_status,
    }
    items = experiment_service.list_experiments(
        db, limit=limit, offset=offset, **filters
    )
    total = experiment_service.count_experiments(db, **filters)
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get(
    "/experiments/{experiment_id}/plans",
    response_model=ExperimentPlanHistoryResponse,
)
def get_experiment_plan_history(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    experiment = require_experiment(db, experiment_id)
    plans = experiment_service.list_experiment_plans(db, experiment_id)
    return {
        "experiment_id": experiment.experiment_id,
        "current_plan_version": experiment.current_plan_version,
        "items": plans,
    }


@router.get(
    "/experiments/{experiment_id}/runs",
    response_model=ModelRunHistoryResponse,
)
def get_experiment_run_history(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: str | None = None,
    run_type: str | None = None,
    training_scope: str | None = None,
    model_key: str | None = None,
):
    require_experiment(db, experiment_id)
    filters = {
        "status": status,
        "run_type": run_type,
        "training_scope": training_scope,
        "model_key": model_key,
    }
    items = execution_service.list_experiment_runs(
        db, experiment_id, limit=limit, offset=offset, **filters
    )
    total = execution_service.count_experiment_runs(
        db, experiment_id, **filters
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get(
    "/experiments/{experiment_id}/comparison",
    response_model=ExperimentComparisonResponse,
)
def get_experiment_comparison(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    experiment = require_experiment(db, experiment_id)
    return execution_service.build_experiment_comparison(db, experiment)


@router.get(
    "/experiments/{experiment_id}/recommendations",
    response_model=RecommendationHistoryResponse,
)
def get_experiment_recommendation_history(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    require_experiment(db, experiment_id)
    items = recommendation_service.list_experiment_recommendations(
        db, experiment_id, limit=limit, offset=offset
    )
    total = recommendation_service.count_experiment_recommendations(db, experiment_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get(
    "/recommendations/{recommendation_id}",
    response_model=RecommendationDetailResponse,
)
def get_recommendation_details(
    recommendation_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    result = recommendation_service.get_recommendation_details(db, recommendation_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Recommendation not found.")
    recommendation, recommended_model, candidates = result
    return {
        "recommendation_id": recommendation.recommendation_id,
        "experiment_id": recommendation.experiment_id,
        "plan_id": recommendation.plan_id,
        "status": recommendation.status,
        "provider": recommendation.provider,
        "llm_model": recommendation.llm_model,
        "recommended_run_id": recommendation.recommended_run_id,
        "reasoning_summary": recommendation.reasoning_summary,
        "created_at": recommendation.created_at,
        "completed_at": recommendation.completed_at,
        "recommended_model": recommended_model,
        "response_payload": recommendation.response_payload,
        "candidates": candidates,
    }


@router.get("/experiments/{experiment_id}/selection", response_model=SelectionItem | None)
def get_current_selection(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    return recommendation_service.get_current_model_selection(db, experiment_id)


@router.get(
    "/experiments/{experiment_id}/selections",
    response_model=SelectionHistoryResponse,
)
def get_selection_history(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    require_experiment(db, experiment_id)
    items = recommendation_service.list_model_selections(
        db, experiment_id, limit=limit, offset=offset
    )
    total = recommendation_service.count_model_selections(db, experiment_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.post(
    "/experiments/{experiment_id}/selection",
    response_model=SelectionItem,
    status_code=201,
)
def submit_model_selection(
    experiment_id: UUID,
    selection: SelectionRequest,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    selection_data = selection.model_dump()
    selection_data["experiment_id"] = experiment_id
    try:
        return recommendation_service.select_model(db, selection_data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="A selection state conflict occurred. Refresh and retry.",
        ) from exc


@router.get(
    "/experiments/{experiment_id}/dashboard",
    response_model=ExperimentDashboardResponse,
)
def get_experiment_dashboard(
    experiment_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    dashboard = dashboard_service.get_experiment_dashboard(db, experiment_id)
    if dashboard is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return dashboard
