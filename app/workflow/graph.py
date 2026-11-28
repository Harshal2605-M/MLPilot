from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.workflow.state import ExperimentState
from app.workflow.nodes import (
    initialize_experiment,
    generate_plan_node,
    validate_plan_node,
    route_after_plan,
    clarification_node,
    await_approval_node,
    process_approval_decision_node,
    route_after_approval,
    ai_revision_node,
    manual_edit_node, 
    execute_experiment_node, 
)


def build_experiment_graph(checkpointer=None):
    builder = StateGraph(ExperimentState)

    # Register nodes
    builder.add_node("initialize", initialize_experiment)
    builder.add_node("generate_plan", generate_plan_node)
    builder.add_node("validate_plan", validate_plan_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("await_approval", await_approval_node)
    builder.add_node(
        "process_approval_decision",
        process_approval_decision_node,
    )
    builder.add_node("ai_revision", ai_revision_node)
    builder.add_node("manual_edit", manual_edit_node)
    builder.add_node("execute_experiment", execute_experiment_node)

    # Define execution sequence
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "generate_plan")

    # Conditional routing after plan generation
    builder.add_conditional_edges(
        "generate_plan",
        route_after_plan,
        {
            "clarification": "clarification",
            "validate_plan": "validate_plan",
        },
    )

    # Validation must succeed before approval
    builder.add_edge("validate_plan", "await_approval")

    # End both branches
    builder.add_edge("clarification", END)
    builder.add_edge(
        "await_approval",
        "process_approval_decision",
    )

    builder.add_conditional_edges(
        "process_approval_decision",
        route_after_approval,
        {
            "execute_experiment": "execute_experiment",
            "ai_revision": "ai_revision",
            "manual_edit": "manual_edit",
            "rejected": END,
            "cancelled": END,
        },
    )
    builder.add_edge("ai_revision", "validate_plan")
    builder.add_edge("manual_edit", "validate_plan")
    builder.add_edge("execute_experiment", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
