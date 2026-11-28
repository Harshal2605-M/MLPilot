
import sys
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

from app.database import create_connection_pool


class PersistenceState(TypedDict):
    message: str


def save_message(state: PersistenceState):
    return {"message": state["message"]}


def build_test_graph(checkpointer):
    builder = StateGraph(PersistenceState)

    builder.add_node("save_message", save_message)
    builder.add_edge(START, "save_message")
    builder.add_edge("save_message", END)

    return builder.compile(checkpointer=checkpointer)


config = {
    "configurable": {
        "thread_id": "mlpilot-persistence-test"
    }
}

mode = sys.argv[1] if len(sys.argv) > 1 else None

pool = create_connection_pool()

try:
    pool.open(wait=True)

    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    graph = build_test_graph(checkpointer)

    if mode == "write":
        graph.invoke(
            {"message": "MLPilot PostgreSQL persistence verified"},
            config=config,
        )

        print("Checkpoint written successfully.")

    elif mode == "read":
        saved_state = graph.get_state(config)

        print("Retrieved state:", saved_state.values)

        assert (
            saved_state.values.get("message")
            == "MLPilot PostgreSQL persistence verified"
        )

        print("Persistence verification passed!")

    else:
        print("Usage: write or read")

finally:
    pool.close()
