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

    return dedent (f"""
    You are the Experiment Planner for MLPilot.

    Your responsibility is to select evaluation metrics based on
    the user's business objective and dataset characteristics.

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
    optional secondary metric and reasoning.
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
        PlannerResponse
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