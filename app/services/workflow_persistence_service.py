
from uuid import UUID

from sqlalchemy import select

from app.db.session import SessionLocal
from app.models.experiment import Experiment
from app.models.experiment_plan import ExperimentPlan


def create_experiment_record(state: dict) -> UUID:
    """
    Persist an experiment when its workflow starts.

    Repeated calls with the same experiment ID are safe:
    an existing matching experiment is returned instead of duplicated.
    """

    required_fields = (
        "experiment_id",
        "dataset_reference",
        "dataset_hash",
        "target_column",
        "task_type",
    )

    missing_fields = [
        field for field in required_fields
        if not state.get(field)
    ]

    if missing_fields:
        raise ValueError(
            f"Missing experiment fields: {', '.join(missing_fields)}"
        )

    experiment_id = UUID(str(state["experiment_id"]))

    execution_config = state.get(
        "execution_config",
        {"schema_version": 1},
    )

    if not isinstance(execution_config, dict):
        raise ValueError("Execution config must be a dictionary.")

    execution_config = {
        "schema_version": 1,
        **execution_config,
    }

    dataset_intelligence = state.get("dataset_intelligence")

    dataset_profile = None

    if isinstance(dataset_intelligence, dict):
        dataset_profile = {
            "schema_version": 1,
            **dataset_intelligence,
        }

    with SessionLocal.begin() as db:
        existing = db.get(Experiment, experiment_id)

        if existing is not None:
            immutable_fields = {
                "dataset_reference": state["dataset_reference"],
                "dataset_hash": state["dataset_hash"],
                "target_column": state["target_column"],
                "task_type": state["task_type"],
            }

            for field, expected_value in immutable_fields.items():
                if getattr(existing, field) != expected_value:
                    raise ValueError(
                        f"Experiment {field} does not match "
                        "the existing database record."
                    )

            return existing.experiment_id

        experiment = Experiment(
            experiment_id=experiment_id,
            name=state.get("name"),
            dataset_reference=state["dataset_reference"],
            dataset_hash=state["dataset_hash"],
            dataset_filename=state.get("dataset_filename"),
            dataset_size_bytes=state.get("dataset_size_bytes"),
            target_column=state["target_column"],
            task_type=state["task_type"],
            use_case=state.get("use_case"),
            status="planning",
            approval_status="pending",
            execution_status="not_started",
            current_plan_version=None,
            execution_config=execution_config,
            dataset_profile=dataset_profile,
        )

        db.add(experiment)
        db.flush()

    return experiment_id


def save_plan_version(
    experiment_id: str | UUID,
    version: int,
    plan_data: dict,
    created_by: str = "llm",
    source_plan_id: str | UUID | None = None,
) -> UUID:
    """
    Save an immutable experiment plan version.

    Plan insertion and current_plan_version update happen
    in one database transaction.

    Replaying the same version with the same content is safe.
    """

    experiment_id = UUID(str(experiment_id))

    if version < 1:
        raise ValueError("Plan version must be at least 1.")

    if not isinstance(plan_data, dict) or not plan_data:
        raise ValueError("Plan data must be a non-empty dictionary.")

    if created_by not in {"system", "user", "llm"}:
        raise ValueError("Invalid plan creator.")

    source_id = (
        UUID(str(source_plan_id))
        if source_plan_id is not None
        else None
    )

    versioned_plan_data = {
        "schema_version": 1,
        **plan_data,
    }

    with SessionLocal.begin() as db:
        experiment = db.scalar(
            select(Experiment)
            .where(Experiment.experiment_id == experiment_id)
            .with_for_update()
        )

        if experiment is None:
            raise ValueError("Experiment does not exist.")

        existing_plan = db.scalar(
            select(ExperimentPlan).where(
                ExperimentPlan.experiment_id == experiment_id,
                ExperimentPlan.version == version,
            )
        )

        # Idempotent replay: return the existing immutable plan.
        if existing_plan is not None:
            if existing_plan.plan_data != versioned_plan_data:
                raise ValueError(
                    "A different plan already exists for this version."
                )

            if existing_plan.source_plan_id != source_id:
                raise ValueError(
                    "Existing plan source does not match."
                )

            if experiment.current_plan_version is None:
                raise ValueError(
                    "Existing plan is not reflected in the experiment version."
                )

            if experiment.current_plan_version < version:
                if experiment.current_plan_version != version - 1:
                    raise ValueError(
                        "Cannot advance the experiment plan version."
                    )

                experiment.current_plan_version = version

            return existing_plan.plan_id

        current_version = experiment.current_plan_version or 0

        if version != current_version + 1:
            raise ValueError(
                f"Expected plan version {current_version + 1}, "
                f"received {version}."
            )

        if version == 1 and source_id is not None:
            raise ValueError(
                "The initial plan cannot have a source plan."
            )

        if version > 1:
            if source_id is None:
                raise ValueError(
                    "A revised plan must reference its source plan."
                )

            source_plan = db.get(ExperimentPlan, source_id)

            if (
                source_plan is None
                or source_plan.experiment_id != experiment_id
                or source_plan.version != current_version
            ):
                raise ValueError(
                    "Source plan must be the current version "
                    "of the same experiment."
                )

        plan = ExperimentPlan(
            experiment_id=experiment_id,
            version=version,
            plan_data=versioned_plan_data,
            created_by=created_by,
            source_plan_id=source_id,
        )

        db.add(plan)
        db.flush()

        experiment.current_plan_version = version

        return plan.plan_id
