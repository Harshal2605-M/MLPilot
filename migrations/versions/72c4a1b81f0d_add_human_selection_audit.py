"""add human selection decision and idempotency audit"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "72c4a1b81f0d"
down_revision: str | Sequence[str] | None = "f24c63ab18d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("model_selections", sa.Column("decision_type", sa.String(40), nullable=True))
    op.add_column("model_selections", sa.Column("idempotency_key", sa.Uuid(), nullable=True))
    op.add_column(
        "model_selections",
        sa.Column(
            "revision_of_selection_id",
            sa.Uuid(),
            sa.ForeignKey("model_selections.selection_id"),
            nullable=True,
        ),
    )
    op.create_check_constraint(
        "ck_model_selections_decision_type",
        "model_selections",
        "decision_type IS NULL OR decision_type IN "
        "('accepted_recommendation', 'overrode_recommendation', 'selected_without_recommendation')",
    )
    op.create_index(
        "uq_model_selections_experiment_idempotency",
        "model_selections",
        ["experiment_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_model_selections_experiment_idempotency",
        table_name="model_selections",
    )
    op.drop_constraint(
        "ck_model_selections_decision_type",
        "model_selections",
        type_="check",
    )
    op.drop_column("model_selections", "revision_of_selection_id")
    op.drop_column("model_selections", "idempotency_key")
    op.drop_column("model_selections", "decision_type")
