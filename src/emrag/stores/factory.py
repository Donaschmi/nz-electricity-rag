from __future__ import annotations

from urllib.parse import urlparse

from emrag.config import Settings


def check_search_endpoint(endpoint: str) -> str:
    """Catch the common copy-paste mistakes before they become an opaque 404."""
    endpoint = endpoint.strip().rstrip("/")
    u = urlparse(endpoint)
    problems = []
    if u.scheme != "https":
        problems.append("it must start with https://")
    if not u.netloc.endswith(".search.windows.net"):
        problems.append(
            "the host must end with .search.windows.net (use the search service URL, "
            "not a portal, Foundry or OpenAI URL)"
        )
    if u.path or u.query:
        problems.append("it must have no path or query (remove everything after .net)")
    if problems:
        raise SystemExit(
            "AZURE_SEARCH_ENDPOINT looks wrong: "
            + "; ".join(problems)
            + ". Expected https://<service-name>.search.windows.net"
        )
    return endpoint


def get_store(settings: Settings):
    if settings.emrag_store == "azure":
        from emrag.stores.azure_search import AzureSearchStore

        if not (settings.azure_search_endpoint and settings.azure_search_api_key):
            raise SystemExit(
                "EMRAG_STORE=azure needs AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY"
            )
        return AzureSearchStore(
            check_search_endpoint(settings.azure_search_endpoint),
            settings.azure_search_api_key,
            settings.azure_search_index,
            vector_weight=settings.emrag_vector_weight,
        )
    from emrag.stores.duckdb_store import DuckDBStore

    return DuckDBStore(settings.emrag_duckdb_path, vector_weight=settings.emrag_vector_weight)
