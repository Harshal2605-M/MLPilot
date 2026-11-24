
import pytest

from app.workflow.nodes import process_approval_decision_node


@pytest.mark.parametrize(
    "action, expected_status",
    [
        ("approve", "approved"),
        ("request_revision", "revision_requested"),
        ("manual_edit", "revision_requested"),
        ("reject", "rejected"),
        ("cancel", "cancelled"),
    ],
)
def test_valid_approval_decisions(action, expected_status):

    state = {
        "user_feedback": {
            "action": action,
            "feedback": "Testing approval decision",
        }
    }

    result = process_approval_decision_node(state)

    assert result["approval_status"] == expected_status


def test_invalid_approval_action_raises_error():

    state = {
        "user_feedback": {
            "action": "unknown_action",
            "feedback": "Invalid action",
        }
    }

    with pytest.raises(
        ValueError,
        match="Invalid approval action",
    ):
        process_approval_decision_node(state)


def test_malformed_approval_decision_raises_error():

    state = {
        "user_feedback": "approve"
    }

    with pytest.raises(
        ValueError,
        match="User decision must be a dictionary",
    ):
        process_approval_decision_node(state)
