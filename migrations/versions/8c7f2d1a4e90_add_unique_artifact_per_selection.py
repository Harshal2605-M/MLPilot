"""add one final artifact per human selection"""
from collections.abc import Sequence

from alembic import op

revision: str = "8c7f2d1a4e90"
down_revision: str | Sequence[str] | None = "72c4a1b81f0d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "uq_model_artifacts_selection_id",
        "model_artifacts",
        ["selection_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "uq_model_artifacts_selection_id",
        table_name="model_artifacts",
    )
