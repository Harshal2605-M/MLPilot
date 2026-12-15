from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.workflow.nodes import (
    advisor_node,
    ai_revision_node,
    await_approval_node,
    await_model_selection_node,
    clarification_node,
    execute_experiment_node,
    final_training_node,
    generate_plan_node,
    initialize_experiment,
    manual_edit_node,
    process_approval_decision_node,
    route_after_approval,
    route_after_plan,
    selection_available,
    selection_unavailable_node,
    selection_waiting_node,
    validate_plan_node,
)
from app.workflow.state import ExperimentState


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
    builder.add_node("advisor", advisor_node)
    builder.add_node("await_model_selection", await_model_selection_node)
    builder.add_node("selection_unavailable", selection_unavailable_node)
    builder.add_node("selection_waiting", selection_waiting_node)
    builder.add_node("final_training", final_training_node)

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
    builder.add_conditional_edges(
        "execute_experiment",
        lambda state: (
            "advisor"
            if state.get("execution_status") == "completed"
            and state.get("ranking_status") == "completed"
            else "selection_unavailable"
        ),
        {"advisor": "advisor", "selection_unavailable": "selection_unavailable"},
    )
    builder.add_conditional_edges(
        "advisor",
        lambda state: "selection_waiting" if selection_available(state) else "selection_unavailable",
        {"selection_waiting": "selection_waiting", "selection_unavailable": "selection_unavailable"},
    )
    builder.add_edge("selection_waiting", "await_model_selection")
    builder.add_edge("await_model_selection", "final_training")
    builder.add_edge("final_training", END)
    builder.add_edge("selection_unavailable", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
