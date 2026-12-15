import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from langgraph.types import Command
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.repositories import execution_repository, recommendation_repository
from app.schemas.artifact_api import ArtifactStatusResponse
from app.schemas.execution_history import ModelRunHistoryResponse
from app.schemas.experiment_dashboard import ExperimentDashboardResponse
from app.schemas.experiment_history import (
    ExperimentHistoryResponse,
    ExperimentPlanHistoryResponse,
)
from app.schemas.model_comparison import ExperimentComparisonResponse
from app.schemas.recommendation_api import (
    RecommendationDetailResponse,
    RecommendationHistoryResponse,
    SelectionHistoryResponse,
    SelectionItem,
    SelectionRequest,
)
from app.services import (
    artifact_service,
    dashboard_service,
    execution_service,
    experiment_service,
    recommendation_service,
)

router = APIRouter()
logger = logging.getLogger(__name__)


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
    evidence_snapshot = recommendation_service.public_advisor_evidence_snapshot(
        recommendation
    )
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
        "prompt_version": getattr(recommendation, "prompt_version", "legacy"),
        "output_schema_version": getattr(recommendation, "output_schema_version", 1),
        "recommended_model": recommended_model,
        "response_payload": recommendation.response_payload,
        "candidates": candidates,
        "evidence_snapshot": evidence_snapshot,
        "advisor_error": (
            getattr(recommendation, "error_message", None)
            if recommendation.status == "failed"
            and evidence_snapshot is not None
            else None
        ),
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
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    selection_data = selection.model_dump()
    selection_data["experiment_id"] = experiment_id
    graph = request.app.state.experiment_graph
    config = {"configurable": {"thread_id": str(experiment_id)}}
    try:
        saved_state = graph.get_state(config)
    except Exception as exc:
        logger.exception("Unable to read workflow checkpoint for model selection")
        raise HTTPException(
            status_code=503,
            detail="Workflow checkpoint is temporarily unavailable; selection was not saved.",
        ) from exc
    try:
        if not saved_state.values:
            raise HTTPException(status_code=404, detail="Workflow checkpoint not found.")
        state = saved_state.values
        if str(state.get("experiment_id")) != str(experiment_id):
            raise HTTPException(status_code=404, detail="Workflow checkpoint does not match the experiment.")
        if state.get("selection_status") == "selection_unavailable":
            raise HTTPException(
                status_code=409,
                detail="Model selection is unavailable because no eligible candidates were ranked.",
            )
        if "await_model_selection" not in (saved_state.next or ()):
            prior = recommendation_repository.get_selection_by_idempotency_key(
                db, experiment_id, selection.idempotency_key
            )
            is_revision = selection.revision and state.get("selection_status") == "selected"
            if prior is None and not is_revision:
                raise HTTPException(status_code=409, detail="Workflow is not waiting for model selection.")
        selection_row = recommendation_service.select_model(db, selection_data, state)
        if (
            state.get("selection_status") == "selected"
            and str(state.get("selection_id")) == str(selection_row.selection_id)
        ):
            return selection_row
        if (
            "await_model_selection" not in (saved_state.next or ())
            and not selection_row.is_current
        ):
            return selection_row
        if selection.revision and state.get("selection_status") == "selected":
            run = execution_repository.get_run_by_id(db, selection_row.selected_run_id)
            if run is None:
                raise HTTPException(status_code=409, detail="Persisted selected run is unavailable.")
            plan = next(
                item for item in experiment_service.list_experiment_plans(db, experiment_id)
                if item.plan_id == run.plan_id
            )
            try:
                graph.update_state(config, {
                "selection_status": "selected",
                "selection_id": str(selection_row.selection_id),
                "selected_run_id": str(run.run_id),
                "recommendation_id": str(selection_row.recommendation_id) if selection_row.recommendation_id else None,
                "selection_decision": selection_row.decision_type,
                "selected_model_key": run.model_key,
                "selected_model_name": run.model_name,
                "selected_model_config": run.model_config,
                "selected_preprocessing_config": run.preprocessing_config,
                "selected_plan_id": str(plan.plan_id),
                "selected_plan_version": plan.version,
                })
            except Exception as exc:
                logger.exception("Human selection revision checkpoint update failed")
                raise HTTPException(
                    status_code=503,
                    detail="Selection was persisted but checkpoint update failed; retry with the same idempotency key.",
                ) from exc
            return selection_row
        if "await_model_selection" not in (saved_state.next or ()):
            raise HTTPException(status_code=409, detail="Workflow is not waiting for model selection.")
        run = execution_repository.get_run_by_id(db, selection_row.selected_run_id)
        if run is None:
            raise HTTPException(status_code=409, detail="Persisted selected run is unavailable.")
        plan = next(
            item for item in experiment_service.list_experiment_plans(db, experiment_id)
            if item.plan_id == run.plan_id
        )
        resume_value = {
            "selection_id": str(selection_row.selection_id),
            "selected_run_id": str(run.run_id),
            "recommendation_id": str(selection_row.recommendation_id) if selection_row.recommendation_id else None,
            "decision_type": selection_row.decision_type,
            "model_key": run.model_key,
            "model_name": run.model_name,
            "model_config": run.model_config,
            "preprocessing_config": run.preprocessing_config,
            "plan_id": str(plan.plan_id),
            "plan_version": plan.version,
        }
        try:
            graph.invoke(Command(resume=resume_value), config=config)
        except Exception as exc:
            logger.exception("Human selection checkpoint resume failed")
            raise HTTPException(
                status_code=503,
                detail="Selection was persisted but workflow resume failed; retry with the same idempotency key.",
            ) from exc
        return selection_row
    except HTTPException:
        raise
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="A selection state conflict occurred. Refresh and retry.",
        ) from exc
    except SQLAlchemyError as exc:
        logger.exception("Human selection persistence failed")
        raise HTTPException(
            status_code=503,
            detail="Selection persistence failed; retry the request.",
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


@router.post("/experiments/{experiment_id}/advisor/retry")
def retry_experiment_advisor(
    experiment_id: UUID,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    graph = request.app.state.experiment_graph
    config = {"configurable": {"thread_id": str(experiment_id)}}
    saved_state = graph.get_state(config)
    if not saved_state.values:
        raise HTTPException(status_code=404, detail="Workflow checkpoint not found.")

    state = saved_state.values
    if str(state.get("experiment_id")) != str(experiment_id):
        raise HTTPException(status_code=404, detail="Workflow checkpoint does not match the experiment.")
    if state.get("selection_status") == "selected" or recommendation_service.get_current_model_selection(db, experiment_id):
        raise HTTPException(status_code=409, detail="Advisor retry is locked after human model selection.")
    ranking = (state.get("experiment_results") or {}).get("ranking") or {}
    if state.get("approval_status") != "approved":
        raise HTTPException(status_code=409, detail="Experiment plan is not approved.")
    if state.get("execution_status") != "completed":
        raise HTTPException(status_code=409, detail="Experiment execution is not complete.")
    if state.get("ranking_status") != "completed":
        raise HTTPException(status_code=409, detail="Deterministic ranking is not complete.")
    if not ranking.get("ranking"):
        raise HTTPException(status_code=409, detail="No eligible candidates are available for advice.")

    try:
        result = graph.invoke(
            Command(
                update={"advisor_status": "pending", "advisor_error": None},
                goto="advisor",
            ),
            config=config,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "experiment_id": experiment_id,
        "advisor_status": result.get("advisor_status"),
        "recommendation_id": result.get("recommendation_id"),
    }


def _artifact_response(experiment_id: UUID, artifact, state: dict | None = None) -> dict:
    if artifact is None:
        artifact_status = (state or {}).get("artifact_status", "not_started")
        artifact_error = (state or {}).get("artifact_error")
        if artifact_status == "verified":
            artifact_status = "failed"
            artifact_error = "Verified artifact metadata is unavailable."
        return {
            "experiment_id": experiment_id,
            "status": artifact_status,
            "final_run_id": (state or {}).get("final_run_id"),
            "selection_id": (state or {}).get("selection_id"),
            "error": artifact_error,
        }
    metadata = artifact.artifact_metadata or {}
    response = {
        "experiment_id": experiment_id,
        "status": artifact.status,
        "artifact_id": artifact.artifact_id,
        "final_run_id": artifact.final_run_id,
        "selection_id": artifact.selection_id,
        "artifact_type": artifact.artifact_type,
        "file_name": artifact.file_name,
        "file_format": artifact.file_format,
        "size_bytes": artifact.size_bytes,
        "checksum_sha256": artifact.checksum_sha256 if artifact.status == "verified" else None,
        "created_at": artifact.created_at,
        "error": metadata.get("failure_message") if artifact.status == "failed" else None,
    }
    if artifact.status == "verified" and artifact_service.verify_artifact_file(artifact) is None:
        response["status"] = "failed"
        response["checksum_sha256"] = None
        response["error"] = "Artifact integrity verification failed."
    return response


@router.get(
    "/experiments/{experiment_id}/artifact",
    response_model=ArtifactStatusResponse,
)
def get_experiment_artifact(
    experiment_id: UUID,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    artifact = artifact_service.get_current_selection_artifact(db, experiment_id)
    state = request.app.state.experiment_graph.get_state(
        {"configurable": {"thread_id": str(experiment_id)}}
    ).values
    return _artifact_response(experiment_id, artifact, state)


@router.post(
    "/experiments/{experiment_id}/artifact/retry",
    response_model=ArtifactStatusResponse,
)
def retry_experiment_artifact(
    experiment_id: UUID,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    require_experiment(db, experiment_id)
    selection = recommendation_service.get_current_model_selection(db, experiment_id)
    if selection is None:
        raise HTTPException(status_code=409, detail="A persisted human selection is required.")
    graph = request.app.state.experiment_graph
    config = {"configurable": {"thread_id": str(experiment_id)}}
    try:
        state = graph.get_state(config)
        if not state.values or str(state.values.get("experiment_id")) != str(experiment_id):
            raise HTTPException(status_code=404, detail="Workflow checkpoint not found.")
        if state.values.get("selection_status") != "selected":
            raise HTTPException(status_code=409, detail="Workflow has no completed human selection.")
        # Resume only M5.10. This deliberately bypasses candidate execution, ranking and Advisor.
        result = graph.invoke(Command(goto="final_training"), config=config)
    except HTTPException:
        raise
    except artifact_service.ArtifactGenerationInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    artifact = artifact_service.get_current_selection_artifact(db, experiment_id)
    return _artifact_response(experiment_id, artifact, result)


@router.get("/artifacts/{artifact_id}/download")
def download_model_artifact(
    artifact_id: UUID,
    db: Annotated[Session, Depends(get_db)],
):
    artifact = recommendation_repository.get_artifact_by_id(db, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    if artifact.status != "verified":
        raise HTTPException(status_code=409, detail="Artifact is not ready for download.")
    run = execution_repository.get_run_by_id(db, artifact.final_run_id)
    selection = recommendation_service.get_current_model_selection(db, artifact.experiment_id)
    if (
        run is None or run.experiment_id != artifact.experiment_id
        or run.run_type != "final_training"
        or selection is None or selection.selection_id != artifact.selection_id
    ):
        raise HTTPException(status_code=404, detail="Artifact ownership could not be verified.")
    path = artifact_service.verify_artifact_file(artifact)
    if path is None:
        raise HTTPException(status_code=409, detail="Artifact failed integrity verification.")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=artifact.file_name or f"{artifact.artifact_id}.pkl",
    )
