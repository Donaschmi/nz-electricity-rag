from __future__ import annotations

from emrag.config import Settings


def get_store(settings: Settings):
    if settings.emrag_store == "azure":
        from emrag.stores.azure_search import AzureSearchStore

        if not (settings.azure_search_endpoint and settings.azure_search_api_key):
            raise SystemExit(
                "EMRAG_STORE=azure needs AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY"
            )
        return AzureSearchStore(
            settings.azure_search_endpoint,
            settings.azure_search_api_key,
            settings.azure_search_index,
        )
    from emrag.stores.duckdb_store import DuckDBStore

    return DuckDBStore(settings.emrag_duckdb_path)
