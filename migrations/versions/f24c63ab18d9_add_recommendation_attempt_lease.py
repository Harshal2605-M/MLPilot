"""add recommendation attempt lease fields

Revision ID: f24c63ab18d9
Revises: ec9aff50eadf
Create Date: 2026-12-15

"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f24c63ab18d9"
down_revision: str | Sequence[str] | None = "ec9aff50eadf"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "model_recommendations",
        sa.Column("attempt_token", sa.Uuid(), nullable=True),
    )
    op.add_column(
        "model_recommendations",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("model_recommendations", "lease_expires_at")
    op.drop_column("model_recommendations", "attempt_token")
