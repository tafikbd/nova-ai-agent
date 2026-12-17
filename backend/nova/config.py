from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    nova_api_token: str = ""
    nova_secret_key: str = ""
    database_url: str = "sqlite+aiosqlite:///./nova.db"
    cors_origins: str = "http://localhost:8000"
    frontend_url: str = "http://localhost:8000"
    github_client_id: str = ""
    github_client_secret: str = ""
    github_redirect_uri: str = "http://localhost:8000/api/github/callback"
    nova_allow_private_mcp: bool = False
    task_timeout_seconds: int = 300
    task_max_retries: int = 2

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
