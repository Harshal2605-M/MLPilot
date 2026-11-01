from langchain_groq import ChatGroq

from app.config import settings


def get_llm():

    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not configured")

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0
    )