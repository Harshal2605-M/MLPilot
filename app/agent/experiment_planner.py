
import json
from textwrap import dedent

from app.agent.llm_client import get_llm
from app.schemas.planner_response import PlannerResponse


def validate_planner_inputs(
    use_case,
    task_type,
    dataset_intelligence,
):
    """Validate inputs required by the Experiment Planner."""

    if not isinstance(use_case, str) or not use_case.strip():
        return False, "Please describe the objective of your ML task."

    use_case = use_case.strip()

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
    """Build the prompt for LLM-based metric selection."""

    return dedent(f"""
    You are the Experiment Planner for MLPilot.

    Your responsibility is to select evaluation metrics based on
    the user's business objective and dataset characteristics.

    IMPORTANT OUTPUT FORMAT:

    Return a valid JSON object matching this exact structure:

    {{
        "status": "plan_generated",
        "clarification_question": null,
        "plan": {{
            "task_type": "{task_type}",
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

    USER USE CASE:
    {use_case}

    TASK TYPE:
    {task_type}

    DATASET INTELLIGENCE:
    {json.dumps(dataset_intelligence, indent=2, default=str)}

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
    8. Do not select models or preprocessing techniques.
    9. Provide evidence-based reasoning.
    10. If the use case is missing or insufficiently clear,
        request clarification instead of guessing.
    11. For classification, precision, recall and f1 represent
        weighted-average metrics when used for Python ranking.

    IMPORTANT:
    - Return status as either needs_clarification or plan_generated.
    - If clarification is needed, provide a specific question and no plan.
    - If the plan is generated, provide the task type, primary metric,
      optional secondary metric and reasoning inside the plan object.
    """)


def generate_experiment_plan(
    use_case,
    task_type,
    dataset_intelligence,
):
    """Generate an experiment plan using the Groq LLM."""

    # 1. Validate planner inputs.
    is_valid, message = validate_planner_inputs(
        use_case,
        task_type,
        dataset_intelligence,
    )

    # 2. Request clarification if use case is missing.
    if not is_valid:
        return PlannerResponse(
            status="needs_clarification",
            clarification_question=message,
            plan=None,
        )

    # 3. Build the LLM prompt.
    prompt = build_planner_prompt(
        use_case,
        task_type,
        dataset_intelligence,
    )

    # 4. Initialize the LLM.
    llm = get_llm()

    # 5. Configure structured output.
    structured_llm = llm.with_structured_output(
        PlannerResponse,
        method="json_mode",
    )

    # 6. Generate the structured response.
    response = structured_llm.invoke(prompt)

    # 7. Verify that the generated response matches the task type.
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

    # 1. Validate revision inputs.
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

    # 2. Build revision prompt.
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

    RULES:
    1. Return a valid JSON object matching PlannerResponse.
    2. Return status as plan_generated.
    3. Preserve the existing task type.
    4. Follow the user's feedback where it is valid.
    5. Select metrics only from the existing allowed metric list.
    6. Select one primary metric.
    7. Select an optional secondary metric.
    8. Primary and secondary metrics must be different.
    9. Provide evidence-based reasoning.
    10. Do not invent dataset statistics.
    11. Do not select models or preprocessing techniques.
    12. Do not blindly follow feedback that conflicts with
        the task type or supported metrics.
    13. Return JSON only. No Markdown code fences.

    For classification, allowed metrics:
    accuracy, precision, recall, f1

    For regression, allowed metrics:
    r2, mae, mse, rmse

    IMPORTANT OUTPUT FORMAT:

    For a successful revision, return this exact JSON structure:

    {{
        "status": "plan_generated",
        "clarification_question": null,
        "plan": {{
            "task_type": "{task_type}",
            "primary_metric": "selected metric",
            "secondary_metric": "selected metric or null",
            "reasoning": "Evidence-based explanation."
        }}
    }}

    Do not place task_type, primary_metric, secondary_metric,
    or reasoning at the root level.

    All experiment plan fields must be nested inside "plan".
    """)

    # 3. Initialize LLM and structured output.
    llm = get_llm()

    structured_llm = llm.with_structured_output(
        PlannerResponse,
        method="json_mode",
    )

    # 4. Generate revised plan.
    response = structured_llm.invoke(prompt)

    # 5. Validate revised response.
    if response.status != "plan_generated":
        raise ValueError(
            "AI revision must produce a valid experiment plan."
        )

    if response.plan.task_type != task_type:
        raise ValueError(
            "Revised plan task type does not match detected task type."
        )

    return response
