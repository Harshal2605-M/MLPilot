import math
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command

from app.api.v1.experiments import router as experiments_v1_router
from app.config import settings
from app.database import create_connection_pool
from app.ml.engine import run_baseline_experiment
from app.ml.profiling import profile_dataset
from app.schemas.workflow_decision import WorkflowDecision
from app.services.dataset_service import (
    get_dataset_metadata,
    read_csv_upload,
    store_dataset,
)
from app.workflow.dataset_context import prepare_workflow_context
from app.workflow.graph import build_experiment_graph


@asynccontextmanager
async def lifespan(app: FastAPI):

    pool = create_connection_pool()

    try:
        pool.open(wait=True)

        checkpointer = PostgresSaver(pool)
        checkpointer.setup()

        app.state.db_pool = pool
        app.state.checkpointer = checkpointer
        app.state.experiment_graph = build_experiment_graph(
            checkpointer=checkpointer
        )

        yield

    finally:
        pool.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(experiments_v1_router, prefix="/api/v1")


def make_json_safe(value):
    """Convert NumPy values and nested structures into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": settings.app_version,
    }


@app.post("/profile")
async def profile_csv(
    file: Annotated[UploadFile, File()],
    target_column: str = Form(...),
):

    try:
        df = await read_csv_upload(file)
        profile = profile_dataset(df, target_column)
        return profile

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post("/experiment")
async def run_experiment(
    file: Annotated[UploadFile, File()],
    target_column: str = Form(...),
    selected_task_type: str | None = Form(None),
    use_case: str | None = Form(None),
):
    try:
        df = await read_csv_upload(file)

        result = run_baseline_experiment(
            df=df,
            target_column=target_column,
            selected_task_type=selected_task_type,
            use_case=use_case,
        )

        if result["status"] == "needs_clarification":
            response = {
                "status": "needs_clarification",
                "clarification_question": result["clarification_question"],
                "task_type": result["task_type"],
                "target_column": result["target_column"],
                "use_case": result["use_case"],
                "dataset_intelligence": result["dataset_intelligence"],
                "message": "Additional information is required before generating the experiment plan.",
            }

            return jsonable_encoder(make_json_safe(response))

        # Extract serializable results for each model.
        model_results = {
            model_name: {
                "status": model_result["status"],
                "evaluation_metrics": model_result["evaluation_metrics"],
                "error": model_result["error"],
            }
            for model_name, model_result in result["model_results"].items()
        }

        response = {
            "status": result["status"],
            "task_type": result["task_type"],
            "target_column": result["target_column"],
            "use_case": result["use_case"],

            "dataset_summary": {
                "rows": len(df),
                "columns": len(df.columns),
                "features": len(result["X_test"].columns),
                "training_rows": len(df) - len(result["X_test"]),
                "test_rows": len(result["X_test"]),
            },

            "metric_configuration": result["metric_configuration"],

            "model_results": model_results,

            "ranking": result["ranking"],

            "dataset_intelligence": result["dataset_intelligence"],

            "numerical_analysis": result["numerical_analysis"],
            "categorical_analysis": result["categorical_analysis"],
            "excluded_features": result["excluded_features"],

            "successful_models": result["successful_models"],
            "failed_models": result["failed_models"],
            "total_models": result["total_models"],

            "message": "Experiment execution finished.",
        }

        return jsonable_encoder(make_json_safe(response))

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post("/workflow/start")
async def start_experiment_workflow(
    request: Request,
    file: Annotated[UploadFile, File()],
    target_column: str = Form(...),
    use_case: str | None = Form(None),
    selected_task_type: str | None = Form(None),
):
    try:
        # 1. Read uploaded CSV.
        df = await read_csv_upload(file)

        # 2. Store dataset and obtain unique reference.
        dataset_reference = store_dataset(df)

        # 3. Retrieve metadata from the actual stored CSV.
        dataset_metadata = get_dataset_metadata(
            dataset_reference
        )

        # 4. Prepare workflow context.
        context = prepare_workflow_context(
            df=df,
            target_column=target_column,
            selected_task_type=selected_task_type,
        )

        # 5. Generate unique experiment ID.
        experiment_id = str(uuid4())

        # 6. Prepare LangGraph initial state.
        initial_state = {
            "experiment_id": experiment_id,
            "dataset_reference": dataset_reference,
            "dataset_hash": dataset_metadata["dataset_hash"],
            "dataset_filename": dataset_metadata["dataset_filename"],
            "dataset_size_bytes": dataset_metadata["dataset_size_bytes"],
            "target_column": target_column,
            "use_case": use_case,
            "task_type": context["task_type"],
            "dataset_intelligence": context["dataset_intelligence"],
            "approval_status": "pending",
            "execution_status": "not_started",
            "ranking_status": "not_started",
            "advisor_status": "not_started",
        }

        # 7. Configure persistent workflow thread.
        config = {
            "configurable": {
                "thread_id": experiment_id,
            }
        }

        # 8. Start LangGraph.
        result = request.app.state.experiment_graph.invoke(
            initial_state,
            config=config,
        )

        # 9. Handle clarification response.
        if result.get("clarification_question"):
            return jsonable_encoder(
                make_json_safe({
                    "status": "needs_clarification",
                    "experiment_id": experiment_id,
                    "dataset_reference": dataset_reference,
                    "clarification_question": result["clarification_question"],
                })
            )

        # 10. Return generated plan and approval information.
        return jsonable_encoder(
            make_json_safe({
                "status": "awaiting_approval",
                "experiment_id": experiment_id,
                "dataset_reference": dataset_reference,
                "plan_version": result["plan_version"],
                "experiment_plan": result["current_plan"].model_dump(),
                "approval_status": result["approval_status"],
                "message": "Experiment plan generated. Human approval is required.",
            })
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post("/workflow/{experiment_id}/decision")
async def submit_experiment_decision(
    experiment_id: str,
    request: Request,
    decision: WorkflowDecision,
):
    config = {
        "configurable": {
            "thread_id": experiment_id
        }
    }

    try:
        # 1. Check whether the experiment exists.
        saved_state = request.app.state.experiment_graph.get_state(config)

        if not saved_state.values:
            raise HTTPException(
                status_code=404,
                detail="Experiment not found."
            )

        # 2. Resume the paused workflow with the user's decision.
        result = request.app.state.experiment_graph.invoke(
            Command(
                resume=decision.model_dump(exclude_none=True)
            ),
            config=config,
        )

        # 3. Check whether the workflow paused for another approval.
        awaiting_approval = bool(result.get("__interrupt__"))
        awaiting_selection = "await_model_selection" in tuple(
            getattr(request.app.state.experiment_graph.get_state(config), "next", ()) or ()
        )

        current_plan = result.get("current_plan")
        approval_status = result.get("approval_status")
        execution_status = result.get("execution_status")

        # 4. Determine the response status and message.
        if awaiting_approval:
            response_status = "awaiting_approval"
            message = "A new plan version is ready for approval."

        elif awaiting_selection:
            response_status = "waiting_for_selection"
            message = "Model candidates are ready for human selection."

        elif approval_status == "approved":
            if execution_status == "failed":
                response_status = "failed"
                message = "Experiment execution failed."
            else:
                response_status = "completed"
                message = "Experiment execution finished."

        elif approval_status == "rejected":
            response_status = "rejected"
            message = "Experiment plan rejected."

        elif approval_status == "cancelled":
            response_status = "cancelled"
            message = "Experiment cancelled."

        else:
            response_status = approval_status
            message = "Workflow decision processed."

        # 5. Return the updated workflow information.
        response = {
            "experiment_id": experiment_id,
            "status": response_status,
            "plan_version": result.get("plan_version"),
            "experiment_plan": (
                current_plan.model_dump()
                if current_plan else None
            ),
            "approval_status": approval_status,
            "execution_status": execution_status,
            "ranking_status": result.get("ranking_status"),
            "advisor_status": result.get("advisor_status"),
            "recommendation_id": result.get("recommendation_id"),
            "selection_status": result.get("selection_status") or (
                "waiting_for_selection" if awaiting_selection else None
            ),
            "selection_id": result.get("selection_id"),
            "selected_run_id": result.get("selected_run_id"),
            "artifact_status": result.get("artifact_status", "not_started"),
            "artifact_id": result.get("artifact_id"),
            "final_run_id": result.get("final_run_id"),
            "artifact_error": result.get("artifact_error"),
            "message": message,
        }

        return jsonable_encoder(make_json_safe(response))

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.get("/workflow/{experiment_id}")
async def get_experiment_status(
    experiment_id: str,
    request: Request,
):

    config = {
        "configurable": {
            "thread_id": experiment_id
        }
    }

    saved_state = request.app.state.experiment_graph.get_state(config)

    if not saved_state.values:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found."
        )

    state = saved_state.values
    current_plan = state.get("current_plan")

    response = {
        "experiment_id": experiment_id,
        "approval_status": state.get("approval_status"),
        "execution_status": state.get("execution_status"),
        "ranking_status": state.get("ranking_status"),
        "advisor_status": state.get("advisor_status"),
        "recommendation_id": state.get("recommendation_id"),
        "selection_status": state.get("selection_status") or (
            "waiting_for_selection"
            if "await_model_selection" in (saved_state.next or ())
            else None
        ),
        "selection_id": state.get("selection_id"),
        "selected_run_id": state.get("selected_run_id"),
        "artifact_status": state.get("artifact_status", "not_started"),
        "artifact_id": state.get("artifact_id"),
        "final_run_id": state.get("final_run_id"),
        "artifact_error": state.get("artifact_error"),
        "plan_version": state.get("plan_version"),
        "current_plan": (
            current_plan.model_dump()
            if current_plan else None
        ),
        "clarification_question": state.get("clarification_question"),
    }

    return jsonable_encoder(make_json_safe(response))


@app.get("/workflow/{experiment_id}/history")
async def get_experiment_plan_history(
    experiment_id: str,
    request: Request,
):
    config = {
        "configurable": {
            "thread_id": experiment_id
        }
    }

    saved_state = request.app.state.experiment_graph.get_state(config)

    if not saved_state.values:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found."
        )

    state = saved_state.values

    return jsonable_encoder(
        make_json_safe({
            "experiment_id": experiment_id,
            "current_version": state.get("plan_version"),
            "plan_history": state.get("plan_history", []),
        })
    )


@app.get("/workflow/{experiment_id}/results")
async def get_experiment_results(
    experiment_id: str,
    request: Request,
):
    config = {
        "configurable": {
            "thread_id": experiment_id
        }
    }

    saved_state = request.app.state.experiment_graph.get_state(config)

    if not saved_state.values:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found."
        )

    state = saved_state.values

    if state.get("execution_status") == "not_started":
        raise HTTPException(
            status_code=409,
            detail="Experiment has not been executed yet."
        )

    if state.get("execution_status") == "running":
        raise HTTPException(
            status_code=409,
            detail="Experiment is still running."
        )

    return jsonable_encoder(
        make_json_safe({
            "experiment_id": experiment_id,
            "approval_status": state.get("approval_status"),
            "execution_status": state.get("execution_status"),
            "ranking_status": state.get("ranking_status"),
            "advisor_status": state.get("advisor_status"),
            "selection_status": state.get("selection_status") or (
                "waiting_for_selection"
                if "await_model_selection" in (saved_state.next or ())
                else None
            ),
            "recommendation_id": state.get("recommendation_id"),
            "artifact_status": state.get("artifact_status", "not_started"),
            "artifact_id": state.get("artifact_id"),
            "final_run_id": state.get("final_run_id"),
            "artifact_error": state.get("artifact_error"),
            "experiment_results": state.get("experiment_results"),
        })
    )
