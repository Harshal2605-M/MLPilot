from app.agent.llm_client import get_llm
from app.schemas.planner_response import PlannerResponse


def test_groq_structured_output():

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        PlannerResponse
    )

    response = structured_llm.invoke(
        """
        The user wants to detect fraudulent transactions.

        Task type: classification.

        Dataset information:
        - Binary classification
        - Imbalanced target

        Generate a metric plan.
        Use recall as primary metric and precision as secondary metric.
        Explain your reasoning.
        """
    )

    print(response)

    assert isinstance(response, PlannerResponse)
    assert response.status == "plan_generated"
    assert response.plan.primary_metric == "recall"
    assert response.plan.secondary_metric == "precision"