"""Shared OpenRouter embedding and PostgreSQL helpers for the RAG pipeline."""

import logging
import math
from time import perf_counter
from urllib.parse import unquote, urlsplit

import pg8000.dbapi
import requests


EMBEDDING_DIMENSION = 1024
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
logger = logging.getLogger("rag_pipeline.utils")


def format_vector(vector: list[float]) -> str:
    """Serialize a numeric vector for PostgreSQL's vector input format."""
    return "[" + ",".join(format(float(value), ".8f") for value in vector) + "]"


def embed_texts(
    texts: list[str],
    model_name: str,
    api_key: str,
    site_url: str | None = None,
    site_name: str | None = None,
) -> list[list[float]]:
    """Get normalized 1024-dimensional embeddings from OpenRouter."""
    if not texts:
        return []

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if site_url:
        headers["HTTP-Referer"] = site_url
    if site_name:
        headers["X-OpenRouter-Title"] = site_name

    logger.info(
        "OpenRouter embedding request started model=%s input_count=%d dimensions=%d "
        "site_url_present=%s site_name_present=%s",
        model_name,
        len(texts),
        EMBEDDING_DIMENSION,
        bool(site_url),
        bool(site_name),
    )
    started_at = perf_counter()
    try:
        response = requests.post(
            OPENROUTER_EMBEDDINGS_URL,
            headers=headers,
            json={
                "model": model_name,
                "input": texts,
                "dimensions": EMBEDDING_DIMENSION,
                "encoding_format": "float",
            },
            timeout=60,
        )
        response.raise_for_status()
    except Exception:
        logger.exception(
            "OpenRouter embedding request failed model=%s input_count=%d "
            "duration_seconds=%.3f",
            model_name,
            len(texts),
            perf_counter() - started_at,
        )
        raise

    logger.info(
        "OpenRouter embedding response received status=%d duration_seconds=%.3f",
        response.status_code,
        perf_counter() - started_at,
    )
    result = response.json()
    data = result.get("data") if isinstance(result, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        logger.error(
            "OpenRouter response shape mismatch expected_embeddings=%d actual_type=%s "
            "actual_count=%s",
            len(texts),
            type(data).__name__,
            len(data) if isinstance(data, list) else "not-a-list",
        )
        raise ValueError("OpenRouter returned an unexpected number of embeddings.")
    if any(not isinstance(item, dict) or not isinstance(item.get("index"), int) for item in data):
        logger.error("OpenRouter response contained malformed embedding records.")
        raise ValueError("OpenRouter returned malformed embedding records.")
    data.sort(key=lambda item: item["index"])
    if [item["index"] for item in data] != list(range(len(texts))):
        logger.error("OpenRouter response contained unexpected embedding indexes.")
        raise ValueError("OpenRouter returned unexpected embedding indexes.")

    embeddings = []
    for item in data:
        embedding = item.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != EMBEDDING_DIMENSION:
            logger.error(
                "OpenRouter returned an invalid embedding dimension model=%s "
                "expected=%d actual=%s",
                model_name,
                EMBEDDING_DIMENSION,
                len(embedding) if isinstance(embedding, list) else "not-a-list",
            )
            raise ValueError(
                f"OpenRouter model {model_name!r} must return vectors of "
                f"{EMBEDDING_DIMENSION} values."
            )

        vector = [float(value) for value in embedding]
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or norm == 0:
            logger.error("OpenRouter returned an invalid or zero-length embedding.")
            raise ValueError("OpenRouter returned an invalid or zero-length embedding.")
        embeddings.append([value / norm for value in vector])

    logger.debug(
        "Validated and normalized %d embeddings dimensions=%d",
        len(embeddings),
        EMBEDDING_DIMENSION,
    )
    return embeddings


def connect_to_database(database_url: str):
    """Connect to PostgreSQL using pg8000's pure-Python DB-API driver."""
    parsed_url = urlsplit(database_url)
    if parsed_url.scheme not in {"postgres", "postgresql"}:
        raise ValueError("DATABASE_URL must use the postgres or postgresql scheme.")
    if not parsed_url.hostname or not parsed_url.username or not parsed_url.path.strip("/"):
        raise ValueError("DATABASE_URL must include a host, username, and database name.")
    if parsed_url.query or parsed_url.fragment:
        raise ValueError("DATABASE_URL query parameters and fragments are not supported.")

    database = unquote(parsed_url.path.lstrip("/"))
    port = parsed_url.port or 5432
    logger.info(
        "Connecting to PostgreSQL host=%s port=%d database=%s",
        parsed_url.hostname,
        port,
        database,
    )
    started_at = perf_counter()
    try:
        connection = pg8000.dbapi.connect(
            host=parsed_url.hostname,
            port=port,
            database=database,
            user=unquote(parsed_url.username),
            password=unquote(parsed_url.password) if parsed_url.password else None,
        )
    except Exception:
        logger.exception(
            "PostgreSQL connection failed host=%s port=%d database=%s "
            "duration_seconds=%.3f",
            parsed_url.hostname,
            port,
            database,
            perf_counter() - started_at,
        )
        raise
    logger.info(
        "PostgreSQL connection established host=%s port=%d database=%s "
        "duration_seconds=%.3f",
        parsed_url.hostname,
        port,
        database,
        perf_counter() - started_at,
    )
    return connection
