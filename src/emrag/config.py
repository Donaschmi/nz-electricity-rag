"""Configuration from environment variables (and an optional .env file). No secrets in code."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Index backend
    emrag_store: Literal["duckdb", "azure"] = "duckdb"
    emrag_duckdb_path: str = "emrag.duckdb"

    # Corpus locations
    emrag_sources: str = "sources.yaml"
    emrag_snapshot_dir: str = "data/snapshot"

    # Embeddings
    emrag_embed_model: str = "BAAI/bge-small-en-v1.5"
    emrag_embed_cache_dir: str = ".cache/fastembed"

    # Chunking (sizes in words; ~0.75 words per token for English)
    emrag_chunk_words: int = 220
    emrag_chunk_overlap: int = 40

    # Retrieval / answering
    emrag_top_k: int = 5
    # Weight of the vector ranking in hybrid RRF (keyword ranking weight is 1).
    # 1.0 = standard RRF (Azure's default). 2.0 was tried: +3 pts hit rate on Azure,
    # -3 pts locally, so it is left at the standard value (see README, Evaluation).
    emrag_vector_weight: float = 1.0
    # Below this cosine similarity for the best hit, the assistant declines to answer.
    # Calibrated on the eval set: answerable questions score >= 0.68, out-of-scope <= 0.62.
    emrag_min_score: float = 0.65
    emrag_llm: Literal["extractive", "azure_openai"] = "extractive"

    # Azure AI Search
    azure_search_endpoint: str | None = None
    azure_search_api_key: str | None = Field(default=None, repr=False)
    azure_search_index: str = "nz-electricity"

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = Field(default=None, repr=False)
    azure_openai_deployment: str | None = None
    azure_openai_api_version: str = "2024-10-21"


@lru_cache
def get_settings() -> Settings:
    return Settings()
