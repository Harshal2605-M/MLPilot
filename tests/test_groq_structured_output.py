
from app.agent.llm_client import get_llm
from app.schemas.planner_response import PlannerResponse


def test_groq_structured_output():

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        PlannerResponse,
        method="json_mode",
    )

    response = structured_llm.invoke(
        """
        You are the MLPilot Experiment Planner.

        Return a valid JSON object matching this exact structure:

        {
            "status": "plan_generated",
            "clarification_question": null,
            "plan": {
                "task_type": "classification",
            "candidate_models": ["Logistic Regression", "Random Forest"],
                "primary_metric": "recall",
                "secondary_metric": "precision",
                "reasoning": "Recall is important for fraud detection because
                missing fraudulent transactions is costly. Precision helps
                measure how many flagged transactions are actually fraudulent."
            }
        }

        The user wants to detect fraudulent transactions.

        Task type: classification.

        Dataset information:
        - Binary classification
        - Imbalanced target

        Use recall as the primary metric and precision as the secondary metric.

        Return JSON only. Do not use Markdown code fences.
        The status must be exactly "plan_generated".
        """
    )

    print(response)

    assert isinstance(response, PlannerResponse)
    assert response.status == "plan_generated"
    assert response.plan is not None
    assert response.plan.task_type == "classification"
    assert response.plan.primary_metric == "recall"
    assert response.plan.secondary_metric == "precision"
