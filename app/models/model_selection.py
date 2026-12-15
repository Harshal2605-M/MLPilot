
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from app.db.base import Base


class ModelSelection(Base):
    __tablename__ = "model_selections"

    __table_args__ = (
        CheckConstraint(
            "decision_type IN ('accepted_recommendation', 'overrode_recommendation', 'selected_without_recommendation')",
            name="ck_model_selections_decision_type",
        ),
        Index(
            "ix_model_selections_experiment_selected",
            "experiment_id",
            "selected_at",
        ),
        Index(
            "uq_model_selections_current_per_experiment",
            "experiment_id",
            unique=True,
            postgresql_where=text("is_current IS TRUE"),
        ),
        Index(
            "uq_model_selections_experiment_idempotency",
            "experiment_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )

    selection_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid4
    )

    experiment_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiments.experiment_id"),
        nullable=False,
    )

    recommendation_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_recommendations.recommendation_id"),
        nullable=True,
    )

    selected_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_runs.run_id"),
        nullable=False,
    )

    selection_source: Mapped[str] = mapped_column(
        String(30), nullable=False
    )

    selection_note: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    decision_type: Mapped[str | None] = mapped_column(String(40), nullable=True)

    idempotency_key: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True
    )

    selected_by_ref: Mapped[str | None] = mapped_column(
        String(200), nullable=True
    )

    selected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    is_current: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default= true(),
    )

    revision_of_selection_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_selections.selection_id"),
        nullable=True,
    )
