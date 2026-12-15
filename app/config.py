
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MLPilot"
    app_version: str = "0.1.0"

    llm_provider: str = "groq"
    groq_api_key: str | None = None
    groq_model: str = "qwen/qwen3.8-27b"

    database_url: str
    artifact_storage_dir: str = "data/artifacts"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
