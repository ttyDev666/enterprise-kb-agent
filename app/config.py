"""Application configuration loaded from environment variables / .env file."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Chat LLM (OpenAI-compatible: DeepSeek / Qwen / OpenAI / SiliconFlow / etc.)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1

    # Optional separate Embedding API (gracefully falls back to BM25-only if unset)
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""

    # Server & storage
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    data_dir: str = "./data"
    max_upload_mb: int = 30

    # Chunking & Retrieval tuning
    parent_chunk_size: int = 1200
    child_chunk_size: int = 350
    child_chunk_overlap: int = 60
    top_k_parents: int = 5
    enable_query_rewrite: bool = True
    min_relevance_score: float = 0.008
    retrieval_cache_max_entries: int = 16
    retrieval_cache_max_chunks: int = 50000

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        return self.data_path / "kb.db"

    @property
    def uploads_path(self) -> Path:
        path = self.data_path / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def effective_embedding_api_key(self) -> str:
        """Use explicit EMBEDDING_API_KEY if set; otherwise inherit LLM_API_KEY only when EMBEDDING_MODEL is configured."""
        if self.embedding_api_key:
            return self.embedding_api_key
        if self.embedding_model and self.llm_api_key:
            return self.llm_api_key
        return ""

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def embeddings_enabled(self) -> bool:
        return bool(self.embedding_model and self.effective_embedding_api_key)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key != "your-llm-api-key-here")


def get_settings() -> Settings:
    return Settings()
