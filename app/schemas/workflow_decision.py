from typing import Literal, Any
from pydantic import BaseModel, Field


class WorkflowDecision(BaseModel):

    action: Literal[
        "approve",
        "request_revision",
        "manual_edit",
        "reject",
        "cancel",
    ]

    feedback: str | None = None

    edits: dict[str, Any] | None = None