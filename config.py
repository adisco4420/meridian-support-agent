from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: str = ""
    openrouter_model: str = "openai/gpt-4o-mini"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    site_url: str = "http://localhost:8000"
    site_name: str = "MeridianElectronicsSupport"

    # Remote MCP server URL — set via MCP_SERVER_URL env var.
    mcp_server_url: str = "https://order-mcp-74afyau24q-uc.a.run.app/mcp"

    # Langfuse tracing — leave blank to disable tracing
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_secret_key and self.langfuse_public_key)


settings = Settings()
