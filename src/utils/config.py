"""
Configuration management using pydantic-settings.
Loads settings from environment variables and .env file.
"""

from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # =========================================================================
    # LLM Configuration
    # =========================================================================
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field(default="gpt-4", description="OpenAI model name")
    openai_temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    # For Responses API + newer models, output can exceed 4096 tokens; keep a higher, configurable cap.
    openai_max_tokens: int = Field(default=8000, ge=100, le=20000)
    
    # Optional alternative providers
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-3-opus-20240229"
    
    google_api_key: Optional[str] = None
    google_model: str = "gemini-pro"
    
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama2"
    
    # =========================================================================
    # External Tool APIs
    # =========================================================================
    openweather_api_key: Optional[str] = None
    serpapi_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    google_maps_api_key: Optional[str] = None
    
    # =========================================================================
    # Vector Database
    # =========================================================================
    chroma_persist_dir: Path = Field(default=Path("./data/chroma"))
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # =========================================================================
    # Application Settings
    # =========================================================================
    log_level: str = Field(default="INFO", description="Logging level")
    max_iterations: int = Field(default=10, ge=1, le=50)
    timeout_seconds: int = Field(default=300, ge=30, le=3600)
    
    enable_rag: bool = True
    enable_critic_agent: bool = True
    enable_visualization: bool = True
    
    # =========================================================================
    # Development Settings
    # =========================================================================
    debug_mode: bool = False
    enable_llm_cache: bool = False
    
    streamlit_server_port: int = 8501
    streamlit_server_address: str = "localhost"
    
    @property
    def project_root(self) -> Path:
        """Get the project root directory."""
        return Path(__file__).parent.parent.parent
    
    @property
    def data_dir(self) -> Path:
        """Get the data directory."""
        data_path = self.project_root / "data"
        data_path.mkdir(exist_ok=True)
        return data_path
    
    @property
    def knowledge_base_dir(self) -> Path:
        """Get the knowledge base directory."""
        kb_path = self.data_dir / "knowledge_base"
        kb_path.mkdir(exist_ok=True)
        return kb_path
    
    def get_chroma_path(self) -> Path:
        """Get the ChromaDB persist directory path."""
        if self.chroma_persist_dir.is_absolute():
            path = self.chroma_persist_dir
        else:
            path = self.project_root / self.chroma_persist_dir
        path.mkdir(parents=True, exist_ok=True)
        return path


# Global settings instance
settings = Settings()

