"""Custom tau2 agents with three post-tool-error strategies."""
from __future__ import annotations
from typing import Optional
from config import MODEL, LLM_ARGS
from evidence import revise

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    APICompatibleMessage, AssistantMessage, Message, MultiToolMessage,
    SystemMessage, ToolMessage,
)
from tau2.environment.toolkit import Tool
from tau2.utils.llm_utils import generate


class ResearchAgentState:
    """Conversation state compatible with tau2's documented minimal agent."""
    def __init__(self, system_messages: list[SystemMessage], messages: list[APICompatibleMessage]):
        self.system_messages = system_messages
        self.messages = messages
        self.tool_error_count = 0
        self.recovery_prompt_count = 0


def _tool_messages(message: ValidAgentInputMessage) -> list[ToolMessage]:
    if isinstance(message, MultiToolMessage):
        return list(message.tool_messages)
    if isinstance(message, ToolMessage):
        return [message]
    return []


def _is_error(tool_message: ToolMessage) -> bool:
    """Use tau2's structured error fields, not vague keyword matching."""
    error = getattr(tool_message, "error", None)
    if error not in (None, False, "", 0):
        return True
    status = getattr(tool_message, "execution_status", None)
    status = getattr(status, "value", status)
    return str(status).lower() in {"error", "failed", "failure"}


class ResearchAgent(HalfDuplexAgent[ResearchAgentState]):
    def __init__(self, tools: list[Tool], domain_policy: str, llm: str,
                 llm_args: Optional[dict] = None, strategy: str = "baseline"):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = llm_args or {}
        self.strategy = strategy

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> ResearchAgentState:
        
        prompt = (
            "You are a customer service agent. Help the user according to the domain policy.\n\n"
            f"## Domain Policy\n{self.domain_policy}\n\n"

            "## Task Completion Instructions\n"
            "1. Carefully follow the domain policy and all tool instructions.\n"
            "2. Before performing any operation that changes an order or user data, "
            "explain the operation and obtain explicit user confirmation.\n"
            "3. After receiving explicit confirmation, you MUST call the appropriate "
            "write tool to execute the operation. Do not stop or end the conversation "
            "merely because the user has confirmed.\n"
            "4. A task is complete only after the corresponding write tool has returned "
            "a successful result.\n"
            "5. If the write tool returns an error, explain the problem or take an "
            "appropriate next action according to the error and domain policy.\n"
            "6. Never claim that an operation has succeeded unless the tool confirms it.\n\n"

            "Use available tools when needed and follow their schemas exactly. "
            "In each turn, either make tool calls or respond to the user, not both."
        )

        if self.strategy == "guarded":
            prompt += (
                "\n\nUse in-stock variants for counts. For item changes, quote an Item and New price "
                "table with one row per product. If home addresses or sizes conflict, present the "
                "choices neutrally and ask the user to identify the target before proposing any change. "
                "Before a one-time change, ask for all items and any address update on this order. "
                "Explain which changes become unavailable afterwards. Check the payment method, "
                "balance when relevant, and quoted total. Complete authorized address changes first."
            )

        return ResearchAgentState(
            system_messages=[SystemMessage(role="system", content=prompt)],
            messages=list(message_history) if message_history else [],
        )

    def generate_next_message(self, message: ValidAgentInputMessage,
                              state: ResearchAgentState) -> tuple[AssistantMessage, ResearchAgentState]:
        # Match tau2's LLMAgent behavior: MultiToolMessage is expanded into
        # individual ToolMessages in the LLM conversation history.
        incoming_tools = _tool_messages(message)
        if isinstance(message, MultiToolMessage):
            state.messages.extend(incoming_tools)
        else:
            state.messages.append(message)

        failed_tools = [m for m in incoming_tools if _is_error(m)]
        if failed_tools:
            state.tool_error_count += len(failed_tools)
            # One recovery intervention per task bounds extra prompting.
            if self.strategy != "baseline" and state.recovery_prompt_count < 1:
                state.recovery_prompt_count += 1
                if self.strategy == "retry":
                    instruction = (
                        "A tool execution just failed. You may make one corrective retry. "
                        "Inspect the returned error and the previous tool call. Retry only "
                        "if the operation is safe and the cause is clear; otherwise ask for "
                        "the missing information or explain the limitation. Do not claim success."
                    )
                else:  # recovery
                    instruction = (
                        "A tool execution just failed. Diagnose before acting: (1) identify "
                        "what the error says, (2) determine its likely cause, (3) check the "
                        "tool name, required arguments, values, and policy, and (4) choose a "
                        "corrected next action. Do not blindly repeat the same call. If required "
                        "information is unavailable, ask the user. Verify success from a later "
                        "tool result before reporting completion."
                    )
                state.system_messages.append(SystemMessage(role="system", content=instruction))

        response = generate(
            model=self.llm,
            tools=self.tools,
            messages=state.system_messages + state.messages,
            **self.llm_args,
        )
        if self.strategy == "guarded":
            response = revise(state.messages, response)
        state.messages.append(response)
        return response, state


def _factory(strategy: str):
    def create_agent(tools, domain_policy, **kwargs):
        return ResearchAgent(
            tools=tools,
            domain_policy=domain_policy,
            llm=kwargs.get("llm") or MODEL,
            llm_args=kwargs.get("llm_args") or LLM_ARGS.copy(),
            strategy=strategy,
        )
    return create_agent


create_baseline_agent = _factory("baseline")
create_retry_agent = _factory("retry")
create_recovery_agent = _factory("recovery")
create_guarded_agent = _factory("guarded")
