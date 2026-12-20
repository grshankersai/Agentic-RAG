"""Service layer between the API controller and the agent."""

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import agent as agent_pipeline
from guardrail import GuardrailChecker
from langchain_core.messages import AIMessage


@dataclass(frozen=True)
class AgentServiceResult:
    state: dict[str, Any]
    run_id: str


async def process_chat_query(query: str) -> AgentServiceResult:
    """Check a chat query, then return a guardrail message or agent result."""
    guardrail_result = await GuardrailChecker().check_query_with_llm(query)
    if not guardrail_result["pass"]:
        return AgentServiceResult(
            state={"messages": [AIMessage(content=guardrail_result["reason"])]},
            run_id=str(uuid4()),
        )

    state = await agent_pipeline.run_agent(query)
    return AgentServiceResult(
        state=state,
        run_id=agent_pipeline.ACTIVE_RUN_ID,
    )
