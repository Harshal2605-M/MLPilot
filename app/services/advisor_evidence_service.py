import math
import re
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml.ranking import (
    HIGHER_IS_BETTER,
    METRIC_MAPPING,
)
from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan
from app.models.run_metric import RunMetric
from app.schemas.advisor_input import (
    AdvisorCandidateEvidence,
    AdvisorEvidenceInput,
    AdvisorMetricEvidence,
)
from app.schemas.experiment_plan import ExperimentPlan as ExperimentPlanSchema
from app.services import execution_service


class NoEligibleAdvisorCandidates(ValueError):
    """The deterministic ranking contains no eligible candidate for advice."""


def build_advisor_evidence(db: Session, state: dict) -> AdvisorEvidenceInput:
    """Build trusted Advisor input from the approved checkpoint and persisted rows."""
    experiment_id = UUID(str(state.get("experiment_id")))
    plan_id = UUID(str(state.get("current_plan_id")))
    if state.get("approval_status") != "approved":
        raise ValueError("Advisor requires an approved workflow checkpoint.")

    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise ValueError("Experiment does not exist.")
    if experiment.execution_status != "completed":
        raise ValueError("Persisted experiment execution is not complete.")

    plan_row = db.scalar(
        select(ExperimentPlan).where(
            ExperimentPlan.plan_id == plan_id,
            ExperimentPlan.experiment_id == experiment_id,
        )
    )
    if plan_row is None:
        raise ValueError("Approved plan does not belong to the experiment.")

    checkpoint_plan = state.get("current_plan")
    if isinstance(checkpoint_plan, ExperimentPlanSchema):
        checkpoint_plan_data = checkpoint_plan.model_dump()
    elif isinstance(checkpoint_plan, dict):
        checkpoint_plan_data = checkpoint_plan
    else:
        raise TypeError("Approved workflow checkpoint has no current plan.")
    plan = ExperimentPlanSchema.model_validate(plan_row.plan_data)
    if plan.model_dump() != checkpoint_plan_data:
        raise ValueError("Checkpoint plan differs from its immutable persisted version.")
    if plan_row.version != state.get("plan_version"):
        raise ValueError("Checkpoint plan version does not match the persisted plan.")
    if plan.task_type != experiment.task_type:
        raise ValueError("Persisted plan task type does not match the experiment.")
    if not plan.candidate_models:
        raise ValueError("Approved plan has no candidate models.")

    results = state.get("experiment_results")
    if state.get("execution_status") != "completed" or not isinstance(results, dict):
        raise ValueError("Completed experiment results are required for Advisor evidence.")
    ranking_state = results.get("ranking")
    if not isinstance(ranking_state, dict) or not isinstance(ranking_state.get("ranking"), list):
        raise TypeError("Persisted ranking evidence is missing from the workflow checkpoint.")

    persisted = execution_service.list_candidate_runs_with_metrics(
        db, experiment_id, plan_id=plan_id
    )
    approved_names = set(plan.candidate_models)
    unexpected_runs = [run.model_name for run, _ in persisted if run.model_name not in approved_names]
    if unexpected_runs:
        raise ValueError("Persisted plan includes runs outside its approved candidate list.")

    # Ranking consumes only test-scope metrics. Non-test rows never reach the Advisor.
    test_persisted = [
        (run, [metric for metric in metrics if metric.metric_scope == "test"])
        for run, metrics in persisted
    ]
    config = {
        "primary_metric": plan.primary_metric,
        "secondary_metric": plan.secondary_metric,
    }
    ranked = execution_service.rank_persisted_candidate_runs(test_persisted, config)
    if not ranked["ranking"]:
        raise NoEligibleAdvisorCandidates("No eligible candidate runs are available for advice.")

    checkpoint_ids = [str(entry.get("run_id")) for entry in ranking_state["ranking"]]
    persisted_ids = [entry["run_id"] for entry in ranked["ranking"]]
    if checkpoint_ids != persisted_ids:
        raise ValueError("Checkpoint ranking differs from ranking recomputed from persisted metrics.")

    runs_by_id = {run.run_id: (run, metrics) for run, metrics in test_persisted}
    candidates = []
    for ranked_item in ranked["ranking"][:3]:
        run_id = UUID(ranked_item["run_id"])
        run, metrics = runs_by_id[run_id]
        if (
            run.experiment_id != experiment_id
            or run.plan_id != plan_id
            or run.run_type != "candidate"
            or run.status != "completed"
        ):
            raise ValueError("Ranked run failed experiment, plan, or eligibility validation.")

        metric_by_name = {metric.metric_name: metric for metric in metrics}
        primary_name = METRIC_MAPPING[plan.primary_metric]
        secondary_name = (
            METRIC_MAPPING[plan.secondary_metric]
            if plan.secondary_metric
            else None
        )
        primary_metric = metric_by_name.get(primary_name)
        if primary_metric is None:
            raise ValueError("Ranked candidate is missing its persisted primary metric.")
        secondary_metric = metric_by_name.get(secondary_name) if secondary_name else None

        _validate_complete_task_metrics(experiment.task_type, metric_by_name)
        metric_evidence = [
            AdvisorMetricEvidence(
                metric_id=metric.metric_id,
                metric_name=metric.metric_name,
                metric_value=metric.metric_value,
                metric_scope="test",
                metric_details=_sanitize(metric.metric_details),
            )
            for metric in sorted(metrics, key=lambda item: item.metric_name)
        ]
        references = sorted({
            reference
            for metric in metric_evidence
            for reference in _metric_references(metric)
        })
        candidates.append(AdvisorCandidateEvidence(
            run_id=run.run_id,
            model_id=run.model_name,
            model_name=run.model_name,
            experiment_id=run.experiment_id,
            plan_id=run.plan_id,
            status="completed",
            rank_position=ranked_item["rank_position"],
            primary_metric_name=primary_name,
            primary_metric_value=primary_metric.metric_value,
            secondary_metric_name=secondary_name,
            secondary_metric_value=(
                secondary_metric.metric_value if secondary_metric else None
            ),
            evaluation_metrics=metric_evidence,
            evidence_references=references,
        ))

    profile_source = state.get("dataset_intelligence")
    if not isinstance(profile_source, dict):
        raise TypeError("Persisted workflow checkpoint has no dataset profile.")
    stored_profile = dict(experiment.dataset_profile or {})
    stored_profile.pop("schema_version", None)
    if _sanitize(stored_profile) != _sanitize(profile_source):
        raise ValueError("Checkpoint dataset profile differs from its persisted experiment snapshot.")
    if state.get("use_case") != experiment.use_case:
        raise ValueError("Checkpoint business context differs from the persisted experiment.")
    if state.get("task_type") != experiment.task_type:
        raise ValueError("Checkpoint task type differs from the persisted experiment.")
    primary_direction: Literal["maximize", "minimize"] = (
        "maximize" if plan.primary_metric in HIGHER_IS_BETTER else "minimize"
    )
    secondary_direction: Literal["maximize", "minimize"] | None = (
        ("maximize" if plan.secondary_metric in HIGHER_IS_BETTER else "minimize")
        if plan.secondary_metric
        else None
    )
    return AdvisorEvidenceInput(
        experiment_id=experiment_id,
        plan_id=plan_id,
        plan_version=plan_row.version,
        task_type=experiment.task_type,
        target_column=experiment.target_column,
        business_use_case=experiment.use_case,
        prediction_objective=experiment.use_case,
        approved_candidate_models=plan.candidate_models,
        primary_metric=plan.primary_metric,
        secondary_metric=plan.secondary_metric,
        primary_metric_direction=primary_direction,
        secondary_metric_direction=secondary_direction,
        dataset_profile=_sanitize(profile_source),
        candidates=candidates,
    )


def validate_advisor_response(evidence: AdvisorEvidenceInput, response) -> None:
    allowed_run_ids = {candidate.run_id for candidate in evidence.candidates}
    if response.recommended_run_id not in allowed_run_ids:
        raise ValueError("Advisor recommended a run outside the eligible top three.")
    analysis_ids = [analysis.run_id for analysis in response.candidate_analyses]
    if len(analysis_ids) != len(set(analysis_ids)) or set(analysis_ids) != allowed_run_ids:
        raise ValueError("Advisor must analyze each supplied candidate exactly once.")
    allowed_references = evidence.reference_set()
    observations = list(_observations(response)) + [response.executive_summary]
    for observation in observations:
        if not set(observation.evidence_references).issubset(allowed_references):
            raise ValueError("Advisor response contains an unresolved evidence reference.")
        _validate_numeric_claims(evidence, observation)
    for limitation in response.limitations:
        if re.search(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?", limitation):
            raise ValueError("Advisor limitations must not introduce uncited numeric claims.")
    if response.output_schema_version != 1:
        raise ValueError("Unsupported Advisor response schema version.")


def _validate_complete_task_metrics(task_type: str, metrics: dict[str, RunMetric]) -> None:
    if task_type == "classification":
        required = {
            "accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
            "precision_macro", "recall_macro", "f1_macro",
        }
        if not required.issubset(metrics):
            raise ValueError("Classification candidate has incomplete persisted metrics.")
        details = metrics["accuracy"].metric_details or {}
        if not all(key in details for key in ("class_metrics", "confusion_matrix", "class_labels")):
            raise ValueError("Classification candidate is missing class or confusion-matrix details.")
        labels = details["class_labels"]
        class_metrics = details["class_metrics"]
        matrix = details["confusion_matrix"]
        if (
            not isinstance(labels, list)
            or not labels
            or not isinstance(class_metrics, dict)
            or not isinstance(matrix, list)
            or len(matrix) != len(labels)
            or any(not isinstance(row, list) or len(row) != len(labels) for row in matrix)
        ):
            raise ValueError("Classification candidate has malformed class or confusion-matrix evidence.")
        if {str(label) for label in labels} != set(class_metrics):
            raise ValueError("Class-wise metrics do not match the persisted class-label order.")
        for metrics_for_class in class_metrics.values():
            if not isinstance(metrics_for_class, dict) or not {
                "precision", "recall", "f1_score", "support"
            }.issubset(metrics_for_class):
                raise ValueError("Class-wise metrics are incomplete.")
    elif task_type == "regression":
        if not {"mae", "mse", "rmse", "r2"}.issubset(metrics):
            raise ValueError("Regression candidate has incomplete persisted metrics.")
    else:
        raise ValueError("Unsupported experiment task type.")


def _metric_references(metric: AdvisorMetricEvidence) -> list[str]:
    refs = [f"{metric.metric_id}#/metric_value"]
    if metric.metric_details is not None:
        refs.extend(_json_references(metric.metric_id, "/metric_details", metric.metric_details))
    return refs


def _json_references(metric_id: UUID, path: str, value: Any) -> list[str]:
    if isinstance(value, dict):
        return [
            ref
            for key, child in value.items()
            for ref in _json_references(metric_id, f"{path}/{_escape(str(key))}", child)
        ]
    if isinstance(value, list):
        refs = []
        for index, child in enumerate(value):
            refs.extend(_json_references(metric_id, f"{path}/{index}", child))
        return refs
    return [f"{metric_id}#{path}"]


def _observations(response):
    for candidate in response.candidate_analyses:
        yield from candidate.strengths
        yield from candidate.weaknesses
        yield from candidate.hypotheses
    yield from response.recommendation_rationale


def _validate_numeric_claims(evidence: AdvisorEvidenceInput, observation) -> None:
    """Require numeric literals in factual statements to occur in cited facts."""
    cited_values: list[float] = []
    for reference in observation.evidence_references:
        metric_id_text, _, pointer = reference.partition("#")
        metric = next((
            item
            for candidate in evidence.candidates
            for item in candidate.evaluation_metrics
            if str(item.metric_id) == metric_id_text
        ), None)
        if metric is None:
            continue
        if pointer == "/metric_value":
            cited_values.append(metric.metric_value)
        elif pointer.startswith("/metric_details/"):
            value: Any = metric.metric_details
            for part in pointer.removeprefix("/metric_details/").split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if isinstance(value, list) and part.isdigit() and int(part) < len(value):
                    value = value[int(part)]
                elif isinstance(value, dict) and part in value:
                    value = value[part]
                else:
                    value = None
                    break
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cited_values.append(float(value))
            elif isinstance(value, str):
                try:
                    cited_values.append(float(value))
                except ValueError:
                    pass

    for token in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?", observation.statement):
        percent = token.endswith("%")
        try:
            number = float(token.rstrip("%"))
        except ValueError:
            continue
        allowed = any(
            math.isclose(number, value, rel_tol=1e-6, abs_tol=1e-9)
            or (
                percent
                and math.isclose(number / 100.0, value, rel_tol=1e-6, abs_tol=1e-9)
            )
            for value in cited_values
        )
        if not allowed:
            raise ValueError("Advisor response includes a numeric claim not present in its cited evidence.")


def _escape(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _sanitize(value: Any, depth: int = 0) -> Any:
    """Bound nested profile/evidence JSON and remove storage/secret-like fields."""
    if depth > 5:
        return "[truncated]"
    if isinstance(value, dict):
        result = {}
        for key, child in list(value.items())[:40]:
            normalized = str(key)
            lowered = normalized.lower()
            if any(part in lowered for part in (
                "secret", "token", "password", "path", "reference", "hash",
                "credential", "uri", "url", "location", "storage", "file",
            )):
                continue
            result[normalized[:120]] = _sanitize(child, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_sanitize(child, depth + 1) for child in value[:50]]
    if isinstance(value, str):
        return value[:500]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "item"):
        return _sanitize(value.item(), depth)
    return str(value)[:500]
