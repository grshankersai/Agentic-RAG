"""FastAPI endpoint for the agentic RAG pipeline."""

import asyncio
import json
import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError, field_validator

from agent_service import process_chat_query


app = FastAPI(
    title="Agentic RAG API",
    description="Submit a question to the document-grounded RAG agent.",
)
logger = logging.getLogger("rag_pipeline.api")
agent_run_lock = asyncio.Lock()


class ChatRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=8000,
        description="Question to answer using the indexed documents.",
    )

    @field_validator("query")
    @classmethod
    def require_non_whitespace_query(cls, value: str) -> str:
        normalized_query = value.strip()
        if not normalized_query:
            raise ValueError("Query must not be blank.")
        return normalized_query


class RetrievedSource(BaseModel):
    uuid: str
    document_id: str
    chunk_id: int
    text_chunk: str
    visual_description: str | None = None
    contextual_chunk: str
    document_type: str | None = None
    content_type: str | None = None
    document_source: str | None = None
    document_category: str | None = None
    file_name: str | None = None
    page_number: int | None = None
    sheet_name: str | None = None
    excel_row_start: int | None = None
    excel_row_end: int | None = None
    created_at: str | None = None
    similarity: float
    retrieved_for: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    run_id: str
    sources: list[RetrievedSource]


def collect_sources(messages: list[Any]) -> list[RetrievedSource]:
    """Extract and deduplicate database records returned by retrieval tools."""
    sources_by_uuid: dict[str, RetrievedSource] = {}
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != "search_documents":
            continue
        if message.status == "error":
            logger.warning(
                "Retrieval tool call failed; source metadata unavailable call_id=%s",
                message.tool_call_id,
            )
            continue
        try:
            payload = json.loads(message.content)
        except (json.JSONDecodeError, TypeError) as error:
            logger.exception(
                "Could not decode retrieval tool response call_id=%s",
                message.tool_call_id,
            )
            raise HTTPException(
                status_code=502,
                detail="The retrieval tool returned invalid source metadata.",
            ) from error

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            logger.error(
                "Retrieval tool response has an invalid shape call_id=%s",
                message.tool_call_id,
            )
            raise HTTPException(
                status_code=502,
                detail="The retrieval tool returned invalid source metadata.",
            )

        query = payload.get("query")
        for result in payload["results"]:
            if not isinstance(result, dict):
                raise HTTPException(
                    status_code=502,
                    detail="The retrieval tool returned invalid source metadata.",
                )
            result = dict(result)
            result["retrieved_for"] = [query] if isinstance(query, str) and query else []
            try:
                source = RetrievedSource.model_validate(result)
            except ValidationError as error:
                logger.exception(
                    "Retrieved database record is missing required source metadata "
                    "call_id=%s",
                    message.tool_call_id,
                )
                raise HTTPException(
                    status_code=502,
                    detail="The retrieval tool returned incomplete source metadata.",
                ) from error

            existing = sources_by_uuid.get(source.uuid)
            if existing is None:
                sources_by_uuid[source.uuid] = source
                continue
            retrieved_for = list(
                dict.fromkeys([*existing.retrieved_for, *source.retrieved_for])
            )
            sources_by_uuid[source.uuid] = existing.model_copy(
                update={
                    "similarity": max(existing.similarity, source.similarity),
                    "retrieved_for": retrieved_for,
                }
            )

    return list(sources_by_uuid.values())


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Run the RAG agent and return its final answer."""
    async with agent_run_lock:
        service_result = await process_chat_query(request.query)
        state = service_result.state
        messages = state.get("messages", [])

        final_message = next(
            (
                message
                for message in reversed(messages)
                if isinstance(message, AIMessage) and not message.tool_calls
            ),
            None,
        )
        if final_message is None:
            logger.error(
                "Agent returned no final assistant message run_id=%s",
                service_result.run_id,
            )
            raise HTTPException(
                status_code=502,
                detail="The agent completed without a final answer.",
            )

        content: Any = final_message.content
        if isinstance(content, str):
            answer = content
        elif isinstance(content, list):
            answer = "\n".join(
                block["text"]
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
        else:
            answer = str(content)
        if not answer.strip():
            logger.error(
                "Agent returned an empty final answer run_id=%s",
                service_result.run_id,
            )
            raise HTTPException(
                status_code=502,
                detail="The agent returned an empty answer.",
            )

        sources = collect_sources(messages)
        logger.info("POST /chat completed run_id=%s", service_result.run_id)
        return ChatResponse(
            answer=answer,
            run_id=service_result.run_id,
            sources=sources,
        )
