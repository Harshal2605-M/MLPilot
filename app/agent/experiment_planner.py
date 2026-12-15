
import json
from textwrap import dedent

from app.agent.llm_client import get_llm
from app.ml.model_registry import get_models
from app.schemas.planner_response import PlannerResponse


def validate_planner_inputs(
    use_case,
    task_type,
    dataset_intelligence,
):
    """Validate inputs required by the Experiment Planner."""

    if not isinstance(use_case, str) or not use_case.strip():
        return False, "Please describe the objective of your ML task."

    if task_type not in {"classification", "regression"}:
        raise ValueError("Invalid task type.")

    if not isinstance(dataset_intelligence, dict) or not dataset_intelligence:
        raise ValueError("Dataset Intelligence must be a non-empty dictionary.")

    return True, None


def build_planner_prompt(
    use_case,
    task_type,
    dataset_intelligence,
):
    """Build the prompt for candidate model and metric selection."""

    supported_models = list(get_models(task_type).keys())

    return dedent(f"""
    You are the Experiment Planner for MLPilot.

    Your responsibility is to propose candidate models and select
    evaluation metrics based on the user's objective and dataset.

    IMPORTANT OUTPUT FORMAT:

    Return a valid JSON object matching this exact structure:

    {{
        "status": "plan_generated",
        "clarification_question": null,
        "plan": {{
            "task_type": "{task_type}",
            "candidate_models": ["registered model identifier"],
            "primary_metric": "selected metric",
            "secondary_metric": "selected metric or null",
            "reasoning": "Evidence-based explanation"
        }}
    }}

    For clarification requests, return:

    {{
        "status": "needs_clarification",
        "clarification_question": "Specific question for the user",
        "plan": null
    }}

    STRICT RULES:
    1. Always include the outer "status" field.
    2. Always put experiment metrics inside the "plan" object.
    3. Never put task_type or metrics at the root level.
    4. Include all required fields.
    5. Return JSON only. No Markdown code fences.
    6. Follow the existing metric selection rules.
    7. The status must be exactly "needs_clarification" or "plan_generated".
    8. Do not use spaces or alternative spellings in the status value.
    9. Select one or more candidate_models from the supported model list.
    10. Use the exact registered model identifiers shown below.
    11. Do not return duplicate model identifiers or model code.
    12. Explain why the selected models fit the dataset and objective.

    USER USE CASE:
    {use_case}

    TASK TYPE:
    {task_type}

    DATASET INTELLIGENCE:
    {json.dumps(dataset_intelligence, indent=2, default=str)}

    SUPPORTED CANDIDATE MODELS FOR {task_type.upper()}:
    {json.dumps(supported_models)}

    METRIC SELECTION RULES:

    For classification, choose only:
    - accuracy
    - precision
    - recall
    - f1

    For regression, choose only:
    - r2
    - mae
    - mse
    - rmse

    DECISION RULES:

    1. Select exactly one primary metric.
    2. Select an optional secondary metric.
    3. Primary and secondary metrics must be different.
    4. Consider the user's business objective.
    5. Consider target distribution and class imbalance.
    6. Use only the supplied dataset information.
    7. Do not invent dataset statistics.
    8. Select only supported candidate models for this task.
    9. Provide evidence-based reasoning.
    10. If the use case is missing or insufficiently clear,
        request clarification instead of guessing.
    11. For classification, precision, recall and f1 represent
        weighted-average metrics when used for Python ranking.

    IMPORTANT:
    - If clarification is needed, provide a specific question and no plan.
    - If the plan is generated, provide the task type, primary metric,
    candidate_models, optional secondary metric and reasoning inside the
    plan object. Do not select preprocessing options outside the existing
    deterministic ML pipeline.
    """)


def _invoke_planner(prompt):
    """
    Invoke the LLM and validate its response.

    Supports both dictionary responses from JSON mode and
    already validated PlannerResponse objects from test doubles.
    """

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        dict,
        method="json_mode",
    )

    raw_response = structured_llm.invoke(prompt)

    # Preserve compatibility with existing mocked LLM responses.
    if isinstance(raw_response, PlannerResponse):
        return raw_response

    if not isinstance(raw_response, dict):
        raise TypeError("Planner returned an invalid response format.")

    response_data = dict(raw_response)

    status = response_data.get("status")

    if not isinstance(status, str):
        raise TypeError("Planner response is missing a valid status.")

    normalized_status = (
        status.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    status_aliases = {
        "needs_clarification": "needs_clarification",
        "need_clarification": "needs_clarification",
        "clarification_needed": "needs_clarification",
        "plan_generated": "plan_generated",
        "generated": "plan_generated",
    }

    normalized_status = status_aliases.get(normalized_status)

    if normalized_status is None:
        raise ValueError(
            f"Planner returned an unsupported status: {status!r}"
        )

    response_data["status"] = normalized_status

    return PlannerResponse.model_validate(response_data)


def generate_experiment_plan(
    use_case,
    task_type,
    dataset_intelligence,
):
    """Generate an experiment plan using the configured LLM."""

    is_valid, message = validate_planner_inputs(
        use_case,
        task_type,
        dataset_intelligence,
    )

    if not is_valid:
        return PlannerResponse(
            status="needs_clarification",
            clarification_question=message,
            plan=None,
        )

    prompt = build_planner_prompt(
        use_case,
        task_type,
        dataset_intelligence,
    )

    response = _invoke_planner(prompt)

    if (
        response.status == "plan_generated"
        and response.plan.task_type != task_type
    ):
        raise ValueError(
            "LLM generated a plan for an incorrect task type."
        )

    return response


def revise_experiment_plan(
    current_plan,
    user_feedback,
    use_case,
    task_type,
    dataset_intelligence,
):
    """Revise an existing experiment plan using human feedback."""

    if not isinstance(user_feedback, str) or not user_feedback.strip():
        raise ValueError("Revision feedback must not be empty.")

    if task_type not in {"classification", "regression"}:
        raise ValueError("Invalid task type.")

    if current_plan.task_type != task_type:
        raise ValueError("Current plan task type mismatch.")

    if not isinstance(dataset_intelligence, dict) or not dataset_intelligence:
        raise ValueError("Dataset Intelligence must be a non-empty dictionary.")

    if not isinstance(use_case, str) or not use_case.strip():
        raise ValueError("Use case must not be empty.")

    prompt = dedent(f"""
    You are the Experiment Planner for MLPilot.

    Your task is to revise an existing experiment plan
    using the user's feedback.

    CURRENT EXPERIMENT PLAN:
    {current_plan.model_dump_json(indent=2)}

    USER FEEDBACK:
    {user_feedback.strip()}

    USER USE CASE:
    {use_case.strip()}

    TASK TYPE:
    {task_type}

    DATASET INTELLIGENCE:
    {json.dumps(dataset_intelligence, indent=2, default=str)}

    SUPPORTED CANDIDATE MODELS FOR {task_type.upper()}:
    {json.dumps(list(get_models(task_type).keys()))}

    RULES:
    1. Return a valid JSON object matching PlannerResponse.
    2. Return status as exactly "plan_generated".
    3. Preserve the existing task type.
    4. Follow the user's feedback where it is valid.
    5. Select metrics only from the existing allowed metric list.
    6. Select one primary metric.
    7. Select an optional secondary metric.
    8. Primary and secondary metrics must be different.
    9. Provide evidence-based reasoning.
    10. Do not invent dataset statistics.
    11. Select only registered model identifiers and do not provide code.
    12. Do not blindly follow feedback that conflicts with
        the task type or supported metrics.
    13. Return JSON only. No Markdown code fences.
    14. Return one or more unique candidate_models using exact identifiers
        from the supported model list.
    15. Explain the candidate model choices in reasoning.

    For classification, allowed metrics:
    accuracy, precision, recall, f1

    For regression, allowed metrics:
    r2, mae, mse, rmse

    IMPORTANT OUTPUT FORMAT:

    {{
        "status": "plan_generated",
        "clarification_question": null,
        "plan": {{
            "task_type": "{task_type}",
            "candidate_models": ["registered model identifier"],
            "primary_metric": "selected metric",
            "secondary_metric": "selected metric or null",
            "reasoning": "Evidence-based explanation."
        }}
    }}

    Do not place task_type, candidate_models, primary_metric, secondary_metric,
    or reasoning at the root level.

    All experiment plan fields must be nested inside "plan".
    """)

    response = _invoke_planner(prompt)

    if response.status != "plan_generated":
        raise ValueError(
            "AI revision must produce a valid experiment plan."
        )

    if response.plan.task_type != task_type:
        raise ValueError(
            "Revised plan task type does not match detected task type."
        )

    return response
