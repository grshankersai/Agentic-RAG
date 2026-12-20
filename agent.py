"""OpenRouter-backed LangGraph agent; custom tools can be added later."""

import asyncio
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from tools import search_documents, search_organogram


LOG_FILE = Path(__file__).resolve().with_name("logs.txt")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"
ACTIVE_RUN_ID = "-"
logger = logging.getLogger("rag_pipeline.agent")
AGENT_INSTRUCTIONS = """You answer questions using the document retrieval tool.
For complex, multi-part, comparison, or synthesis questions, break the request into
focused subquestions and call search_documents separately for each part. You may
call the tool more than once. For simpler questions, search for the key topic.
Ground factual claims in retrieved documents, cite their file name or source, and
state clearly when the retrieved documents do not contain enough evidence. Address
every part of the user's question and do not invent unsupported details.
For questions about SBI's organizational structure or top management organogram,
use search_organogram and rely only on its answer from the organogram PDF. Do not
use search_documents as a substitute for the organogram PDF. For compound questions,
call the appropriate tool for each subject and keep their evidence separate."""


class RunIdFilter(logging.Filter):
    """Attach the active run ID to every record written to the log file."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = ACTIVE_RUN_ID
        return True


def configure_run_logging() -> str:
    """Start a fresh detailed log file and return this run's trace ID."""
    global ACTIVE_RUN_ID
    ACTIVE_RUN_ID = str(uuid4())
    pipeline_logger = logging.getLogger("rag_pipeline")
    pipeline_logger.setLevel(logging.DEBUG)
    pipeline_logger.propagate = False
    for existing_handler in pipeline_logger.handlers[:]:
        pipeline_logger.removeHandler(existing_handler)
        existing_handler.close()

    handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | "
            "run_id=%(run_id)s | %(message)s"
        )
    )
    handler.addFilter(RunIdFilter())
    pipeline_logger.addHandler(handler)
    pipeline_logger.info("Starting RAG run log_file=%s", LOG_FILE)
    return ACTIVE_RUN_ID


def create_agent(tools: Sequence[Any] | None = None):
    """Create the agent with optional custom tools."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in the environment or local .env file.")

    model_name = os.getenv("OPENROUTER_CHAT_MODEL", DEFAULT_MODEL)
    available_tools = [search_documents, search_organogram, *(tools or [])]
    logger.info(
        "Creating agent model=%s tools=%s temperature=0 base_url=%s",
        model_name,
        [available_tool.name for available_tool in available_tools],
        OPENROUTER_BASE_URL,
    )
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=0,
    )
    return create_react_agent(
        llm,
        tools=available_tools,
        prompt=AGENT_INSTRUCTIONS,
    )


def log_message(message: Any, index: int) -> None:
    """Log the complete content of each completed user, assistant, or tool message."""
    if isinstance(message, HumanMessage):
        logger.info("Message[%d] user input: %r", index, message.content)
    elif isinstance(message, AIMessage):
        logger.info(
            "Message[%d] assistant: content=%r tool_calls=%r usage=%r",
            index,
            message.content,
            message.tool_calls,
            message.usage_metadata,
        )
    elif isinstance(message, ToolMessage):
        logger.info(
            "Message[%d] tool response: tool=%s call_id=%s status=%s content=%r",
            index,
            message.name,
            message.tool_call_id,
            message.status,
            message.content,
        )
    else:
        logger.info(
            "Message[%d] type=%s content=%r",
            index,
            getattr(message, "type", type(message).__name__),
            getattr(message, "content", None),
        )


async def run_agent(query: str) -> dict[str, Any]:
    """Invoke the agent with a user query and return the full state."""
    run_id = configure_run_logging()
    started_at = perf_counter()
    logger.info("Agent run started run_id=%s query=%r", run_id, query)
    try:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The user query must be a non-empty string.")

        agent = create_agent()
        final_state: dict[str, Any] | None = None
        logged_message_count = 0
        async for state in agent.astream(
            {"messages": [{"role": "user", "content": query}]},
            stream_mode="values",
        ):
            final_state = state
            messages = state.get("messages", [])
            logger.debug(
                "Graph state update run_id=%s message_count=%d",
                run_id,
                len(messages),
            )
            for index, message in enumerate(
                messages[logged_message_count:], start=logged_message_count
            ):
                log_message(message, index)
            logged_message_count = len(messages)

        if final_state is None:
            raise RuntimeError("The agent completed without returning a state.")

        logger.info(
            "Agent run completed run_id=%s duration_seconds=%.3f message_count=%d",
            run_id,
            perf_counter() - started_at,
            len(final_state.get("messages", [])),
        )
        return final_state
    except Exception:
        logger.exception(
            "Agent run failed run_id=%s duration_seconds=%.3f",
            run_id,
            perf_counter() - started_at,
        )
        raise


if __name__ == "__main__":
    sample_query = "Explain about transport layer?"
    result = asyncio.run(run_agent(sample_query))
    print(result["messages"][-1].content)
