import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LiveKit Configuration
    livekit_url: str
    livekit_api_key: str
    livekit_api_secret: str

    # LLM Configuration
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-20b"

    # Document Ingestion
    docs_dir: str = "docs"

    # Embedding & Vector Store
    embedding_model: str = "BAAI/bge-m3"
    qdrant_path: str = "./data/qdrant"
    collection_name: str = "supermarket_prices"
    chunk_size: int = 500

    # Voice Configuration
    stt_model: str = "deepgram/nova-3"
    stt_language: str = "ar"
    tts_model: str = "eleven_v4_turbo"
    tts_voice: str = "9rd6KlEBqpNafy1C4eH5"


settings = Settings()

# Set environment variables for LiveKit
os.environ.setdefault("LIVEKIT_URL", settings.livekit_url)
os.environ.setdefault("LIVEKIT_API_KEY", settings.livekit_api_key)
os.environ.setdefault("LIVEKIT_API_SECRET", settings.livekit_api_secret)
os.environ.setdefault("GROQ_API_KEY", settings.groq_api_key)
