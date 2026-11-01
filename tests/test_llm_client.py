from app.agent.llm_client import get_llm


def test_groq_connection():
    llm = get_llm()

    response = llm.invoke("Reply with exactly: MLPilot connection successful")

    assert response.content
    print(response.content)
    