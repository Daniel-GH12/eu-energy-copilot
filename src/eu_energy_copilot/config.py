"""Application configuration loaded strictly from environment variables via Pydantic v2."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["ollama", "openai", "anthropic", "gemini"]
EmbeddingProviderName = Literal["fastembed", "ollama", "openai", "lexical_svd"]
RerankerProviderName = Literal["cross_encoder", "hybrid_scorer"]


class Settings(BaseSettings):
    """Typed, validated application settings with strict FinOps and security bounds."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)

    # --- LLM Provider ---
    llm_provider: LLMProviderName = "ollama"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=45.0, gt=0.5, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)

    # Ollama (0 EUR local default)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # Anthropic
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-3-5-haiku-latest"
    anthropic_base_url: str = "https://api.anthropic.com"

    # Google Gemini
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"

    # --- Embeddings & Reranker ---
    embedding_provider: EmbeddingProviderName = "lexical_svd"
    embedding_model: str = "intfloat/multilingual-e5-small"
    ollama_embed_model: str = "nomic-embed-text"
    reranker_provider: RerankerProviderName = "hybrid_scorer"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_prefetch_limit: int = Field(default=12, ge=2, le=50)
    rag_min_rerank_score: float = Field(default=0.22, ge=0.0, le=1.0)

    # --- FinOps Guardrails ---
    max_tokens_per_request: int = Field(default=8000, ge=256, le=64000)
    max_tokens_per_session: int = Field(default=32000, ge=512, le=256000)
    max_eur_per_request: float = Field(default=0.05, ge=0.0, le=5.0)
    max_eur_per_session: float = Field(default=0.25, ge=0.0, le=10.0)
    monthly_budget_eur: float = Field(default=2.0, ge=0.0, le=100.0)

    # --- Storage & Databases ---
    duckdb_path: Path = Path("data/warehouse/eu_energy.duckdb")
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path = Path("data/qdrant_local")
    qdrant_collection: str = "eu_energy_regulations"
    checkpoint_db_path: Path = Path("data/checkpoints/langgraph_checkpoints.sqlite")

    # --- Security & HITL ---
    sql_max_rows: int = Field(default=200, ge=1, le=1000)
    sql_timeout_seconds: float = Field(default=10.0, gt=0.5, le=60.0)
    enable_hitl: bool = True
    hitl_row_threshold: int = Field(default=150, ge=1, le=1000)

    # --- Observability ---
    trace_jsonl_path: Path = Path("logs/traces.jsonl")
    otel_enabled: bool = True
    otel_service_name: str = "eu-energy-copilot"
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    @field_validator("qdrant_url", "langfuse_host", "langfuse_public_key", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
        "qdrant_api_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def active_llm_model(self) -> str:
        """Return the active model name for the configured provider."""
        mapping: dict[LLMProviderName, str] = {
            "ollama": self.ollama_model,
            "openai": self.openai_model,
            "anthropic": self.anthropic_model,
            "gemini": self.gemini_model,
        }
        return mapping[self.llm_provider]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
