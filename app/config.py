from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Lora 5.0 - Assistente de Denúncias Urbanas"
    app_version: str = "0.1.0"
    environment: str = "development"

    use_mock_backend: bool = True
    main_backend_url: str = "http://localhost:8080/api"
    main_backend_timeout: float = 5.0

    session_ttl_seconds: int = 900
    max_active_sessions: int = 500

    llm_provider: str = "fallback"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
