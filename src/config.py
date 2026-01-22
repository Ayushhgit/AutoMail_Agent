"""Application configuration using Pydantic Settings."""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment."""
    
    # Groq
    groq_api_key: str = Field(..., description="Groq API key")
    llm_model: str = Field(default="llama3-70b-8192", description="LLM model name")
    # embedding_model is removed (using local default)
    llm_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    
    # SMTP
    smtp_host: str = Field(default="smtp.gmail.com")
    smtp_port: int = Field(default=587)
    smtp_username: str = Field(default="")
    smtp_password: str = Field(default="")
    
    # SendGrid (optional)
    sendgrid_api_key: str | None = Field(default=None)
    
    # Rate Limiting
    max_emails_per_hour: int = Field(default=50)
    max_emails_per_day: int = Field(default=500)
    
    # Storage paths
    vector_store_path: str = Field(default="./storage/vectors")
    uploads_path: str = Field(default="./storage/uploads")
    logs_path: str = Field(default="./storage/logs")
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
