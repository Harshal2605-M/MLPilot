import json
from textwrap import dedent

from app.agent.llm_client import get_llm
from app.schemas.advisor_input import AdvisorEvidenceInput
from app.schemas.advisor_response import AdvisorResponse

PROMPT_VERSION = "m5.8.4-v1"
OUTPUT_SCHEMA_VERSION = 1


def build_advisor_prompt(evidence: AdvisorEvidenceInput) -> str:
    task_guidance = (
        "Explain weighted versus macro precision, recall, and F1; discuss class-level "
        "performance and precision/recall trade-offs. Discuss false positives and "
        "false negatives only when target labels and confusion-matrix ordering justify it."
        if evidence.task_type == "classification"
        else "Explain MAE, MSE, RMSE, and R2 in context, respecting the Python-supplied "
        "metric direction. Describe error trade-offs without inventing business costs."
    )
    return dedent(f"""
        You are MLPilot's comparative Experiment Advisor. Prompt version: {PROMPT_VERSION}.
        Analyze only the supplied evidence. Python has already selected eligible candidates
        and deterministically ranked them. Do not recalculate, change, or describe a new rank.
        Recommend exactly one supplied run. Do not invent or alter metric values, model IDs,
        dataset facts, or evidence references. Include one candidate analysis for every
        supplied run and no others. The executive summary and every factual strength,
        weakness, and rationale must cite
        one or more supplied evidence references. Put speculation only in hypotheses, clearly
        labeled as such. If label semantics are unknown, do not assign business meaning.
        {task_guidance}
        Relate the comparison to the stated objective. State limitations and uncertainty.
        Return only the structured response matching output schema version 1.

        VERIFIED EVIDENCE:
        {json.dumps(evidence.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)}
    """).strip()


def advise_experiment(evidence: AdvisorEvidenceInput) -> AdvisorResponse:
    structured_llm = get_llm().with_structured_output(
        AdvisorResponse,
        method="json_mode",
    )
    result = structured_llm.invoke(build_advisor_prompt(evidence))
    if isinstance(result, AdvisorResponse):
        return result
    return AdvisorResponse.model_validate(result)
