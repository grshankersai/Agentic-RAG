"""Custom retrieval tools backed by the PostgreSQL pgvector store."""

import json
import logging
import os
from time import perf_counter

from dotenv import load_dotenv
from langchain_core.tools import tool

from rag_utils import (
    DEFAULT_EMBEDDING_MODEL,
    connect_to_database,
    embed_texts,
    format_vector,
)


DEFAULT_RESULT_LIMIT = 5
MAX_RESULT_LIMIT = 10
logger = logging.getLogger("rag_pipeline.tools")

SEARCH_SQL = """
    SELECT
        uuid::text,
        document_id::text,
        chunk_id,
        text_chunk,
        visual_description,
        contextual_chunk,
        document_type,
        content_type,
        document_source,
        document_category,
        file_name,
        page_number,
        sheet_name,
        excel_row_start,
        excel_row_end,
        created_at,
        embedding_vector <=> %s::vector AS cosine_distance
    FROM document_embeddings
    ORDER BY embedding_vector <=> %s::vector
    LIMIT %s
"""


def _search_documents(query: str, top_k: int) -> str:
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    if len(query) > 8000:
        raise ValueError("Search query is too long; split it into focused subqueries.")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer.")
    if not 1 <= top_k <= MAX_RESULT_LIMIT:
        raise ValueError(f"top_k must be between 1 and {MAX_RESULT_LIMIT}.")

    load_dotenv()
    database_url = os.getenv("DATABASE_URL")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not database_url:
        raise RuntimeError("Set DATABASE_URL in the environment or local .env file.")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in the environment or local .env file.")

    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_EMBEDDING_MODEL)
    logger.info(
        "Embedding retrieval query with OpenRouter model=%s query_length=%d",
        model_name,
        len(query.strip()),
    )
    embeddings = embed_texts(
        [query.strip()],
        model_name,
        api_key,
        os.getenv("OPENROUTER_SITE_URL"),
        os.getenv("OPENROUTER_SITE_NAME"),
    )
    if len(embeddings) != 1:
        raise ValueError("Embedding service returned an unexpected number of query vectors.")
    query_vector = format_vector(embeddings[0])
    logger.info("Query embedding ready dimensions=%d", len(embeddings[0]))

    logger.info(
        "Opening vector-store search connection top_k=%d table=document_embeddings",
        top_k,
    )
    connection = connect_to_database(database_url)
    try:
        cursor = connection.cursor()
        try:
            logger.debug("Executing cosine-distance vector search; vector value omitted.")
            cursor.execute(SEARCH_SQL, (query_vector, query_vector, top_k))
            rows = cursor.fetchall()
            logger.info("Vector-store query returned %d rows", len(rows))
        finally:
            cursor.close()
    finally:
        connection.close()
        logger.debug("Vector-store search connection closed")

    results = []
    for row in rows:
        created_at = row[15]
        if created_at is not None and hasattr(created_at, "isoformat"):
            created_at = created_at.isoformat()
        results.append(
            {
                "uuid": row[0],
                "document_id": row[1],
                "chunk_id": row[2],
                "text_chunk": row[3],
                "visual_description": row[4],
                "contextual_chunk": row[5],
                "document_type": row[6],
                "content_type": row[7],
                "document_source": row[8],
                "document_category": row[9],
                "file_name": row[10],
                "page_number": row[11],
                "sheet_name": row[12],
                "excel_row_start": row[13],
                "excel_row_end": row[14],
                "created_at": created_at,
                "similarity": round(1.0 - float(row[16]), 4),
            }
        )
    return json.dumps(
        {
            "query": query.strip(),
            "count": len(results),
            "results": results,
            "message": None if results else "No matching documents were found.",
        },
        ensure_ascii=False,
    )


@tool
def search_documents(query: str, top_k: int = DEFAULT_RESULT_LIMIT) -> str:
    """Search the vector store for document chunks relevant to a focused query.

    Use separate focused queries for separate parts of a complex question.
    Returns matching text, source metadata, and cosine similarity scores.
    """
    started_at = perf_counter()
    logger.info("Tool call started: search_documents query=%r top_k=%r", query, top_k)
    try:
        response = _search_documents(query, top_k)
        logger.info(
            "Tool response from search_documents duration_seconds=%.3f response=%s",
            perf_counter() - started_at,
            response,
        )
        return response
    except Exception:
        logger.exception(
            "Tool call failed: search_documents duration_seconds=%.3f query=%r",
            perf_counter() - started_at,
            query,
        )
        raise
