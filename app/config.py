from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "openai"
    llm_temperature: float = 0.2

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_api_key: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    vector_db: str = "faiss"

    raw_docs_dir: str = "data/raw"
    faiss_index_dir: str = "data/index"

    pinecone_api_key: str = ""
    pinecone_index: str = ""
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"


settings = Settings()
