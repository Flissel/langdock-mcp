#!/usr/bin/env python3
"""
Langdock Multi-Agent Team — AutoGen v0.4 + MCP

A 5-agent team (+ human) that collaboratively manages a Langdock workspace:
  - PlannerAgent:       breaks tasks into steps, coordinates the team
  - AgentBuilderAgent:  creates/updates/disables Langdock agents
  - ChatOperatorAgent:  chats with agents, runs completions
  - KnowledgeAgent:     manages knowledge folders & files
  - AdminAgent:         integrations, users, usage, audit

Uses SelectorGroupChat so the LLM picks the right agent per step.
Human-in-the-loop via UserProxyAgent for approvals.

Usage:
  LANGDOCK_API_KEY=xxx OPENAI_API_KEY=xxx python team.py
  # or set keys in .env
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import List

from dotenv import load_dotenv

load_dotenv()

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import StdioServerParams, mcp_server_tools


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
LANGDOCK_MCP_SERVER = os.path.join(os.path.dirname(__file__), "server.py")
MAX_MESSAGES = 40
# Use Langdock as OpenAI-compatible proxy (no separate OpenAI key needed!)
LANGDOCK_API_KEY = os.environ.get("LANGDOCK_API_KEY", "")
LANGDOCK_REGION = os.environ.get("LANGDOCK_REGION", "eu")
LANGDOCK_BASE_URL = f"https://api.langdock.com/openai/{LANGDOCK_REGION}/v1"
AUTOGEN_MODEL = os.environ.get("AUTOGEN_MODEL", "gpt-5-mini-eu")


# ---------------------------------------------------------------------------
# Tool filtering helpers
# ---------------------------------------------------------------------------
def filter_tools(tools: list, prefixes: List[str]) -> list:
    """Return only tools whose name starts with one of the given prefixes."""
    return [t for t in tools if any(t.name.startswith(p) for p in prefixes)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main(task: str | None = None) -> None:
    # --- Model client (uses Langdock as OpenAI-compatible proxy) ---------
    model_client = OpenAIChatCompletionClient(
        model=AUTOGEN_MODEL,
        base_url=LANGDOCK_BASE_URL,
        api_key=LANGDOCK_API_KEY,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
        },
    )

    # --- Load MCP tools from our Langdock server -------------------------
    server_params = StdioServerParams(
        command=sys.executable,  # current python interpreter
        args=[LANGDOCK_MCP_SERVER],
        read_timeout_seconds=60,
        env={
            **os.environ,
            "LANGDOCK_API_KEY": os.environ.get("LANGDOCK_API_KEY", ""),
        },
    )

    print("Loading Langdock MCP tools...")
    all_tools = await mcp_server_tools(server_params)
    print(f"  Loaded {len(all_tools)} tools: {[t.name for t in all_tools]}")

    # --- Split tools by agent role ---------------------------------------
    agent_builder_tools = filter_tools(all_tools, [
        "langdock_agent_create",
        "langdock_agent_get",
        "langdock_agent_update",
        "langdock_agent_disable",
        "langdock_agent_list_models",
        "langdock_agent_upload_attachment",
    ])

    chat_operator_tools = filter_tools(all_tools, [
        "langdock_agent_chat",
        "langdock_completion_",
        "langdock_embedding_",
    ])

    knowledge_tools = filter_tools(all_tools, [
        "langdock_knowledge_",
    ])

    admin_tools = filter_tools(all_tools, [
        "langdock_integration_",
        "langdock_user_",
        "langdock_usage_",
        "langdock_audit_",
    ])

    print(f"  AgentBuilder: {len(agent_builder_tools)} tools")
    print(f"  ChatOperator: {len(chat_operator_tools)} tools")
    print(f"  Knowledge:    {len(knowledge_tools)} tools")
    print(f"  Admin:        {len(admin_tools)} tools")

    # --- Create agents ---------------------------------------------------
    planner = AssistantAgent(
        "Planner",
        description="Breaks down user requests into steps and coordinates the team. Always speaks first on new tasks.",
        model_client=model_client,
        system_message="""You are the Planner agent for a Langdock workspace management team.

Your job:
1. Analyze the user's request
2. Break it into clear, numbered steps
3. Assign each step to the right team member:
   - AgentBuilder: creates, updates, configures, enables/disables Langdock AI agents
   - ChatOperator: sends messages to agents, runs LLM completions (OpenAI, Anthropic, Google, Mistral)
   - KnowledgeManager: uploads files, searches knowledge folders, manages RAG data
   - Admin: manages integrations, users, usage exports, audit logs
   - User: when human approval or input is needed

Format your plan as:
1. <AgentName>: <specific task description>
2. <AgentName>: <specific task description>
...

After ALL steps are completed and results reported, write a final summary and end with TERMINATE.
Do NOT execute tasks yourself — only plan and coordinate.
""",
    )

    agent_builder = AssistantAgent(
        "AgentBuilder",
        description="Creates, updates, and manages Langdock AI agents. Has tools for agent CRUD, model listing, and attachment upload.",
        model_client=model_client,
        tools=agent_builder_tools,
        system_message="""You are the AgentBuilder. You create and manage Langdock AI agents.

Your tools:
- langdock_agent_create: Create new agents with name, instructions, model, capabilities
- langdock_agent_get: Retrieve agent details by ID
- langdock_agent_update: Update agent properties
- langdock_agent_disable: Enable/disable agents
- langdock_agent_list_models: List available AI models
- langdock_agent_upload_attachment: Upload files to agents

Always report results back to the team after completing a task.
If you need a model ID, use langdock_agent_list_models first.
""",
    )

    chat_operator = AssistantAgent(
        "ChatOperator",
        description="Chats with Langdock agents and runs LLM completions via OpenAI, Anthropic, Google, Mistral proxies.",
        model_client=model_client,
        tools=chat_operator_tools,
        system_message="""You are the ChatOperator. You interact with Langdock agents and run LLM completions.

Your tools:
- langdock_agent_chat: Send messages to a Langdock agent (needs agent_id + messages)
- langdock_completion_openai: OpenAI completion (gpt-5, gpt-5-mini-eu, etc.)
- langdock_completion_anthropic: Anthropic completion (claude-haiku-4-5, etc.)
- langdock_completion_google: Google Gemini completion (gemini-2.5-pro, etc.)
- langdock_completion_mistral: Mistral/Codestral completion
- langdock_embedding_create: Create vector embeddings

For agent_chat, messages use format: [{role: "user", content: "..."}]
The system auto-converts to UIMessage format.

Report all responses back to the team.
""",
    )

    knowledge_manager = AssistantAgent(
        "KnowledgeManager",
        description="Manages Langdock knowledge folders — uploads files, searches content, lists and deletes files.",
        model_client=model_client,
        tools=knowledge_tools,
        system_message="""You are the KnowledgeManager. You manage Langdock knowledge folders for RAG.

Your tools:
- langdock_knowledge_upload_file: Upload a file to a knowledge folder (PDF, DOCX, TXT, MD, HTML, CSV, PPTX)
- langdock_knowledge_list_files: List files in a knowledge folder
- langdock_knowledge_delete_file: Delete a file from a folder
- langdock_knowledge_search: Semantic search across a knowledge folder

You need a folder_id for all operations. Ask the team or user if you don't have one.
Report results back to the team.
""",
    )

    admin = AssistantAgent(
        "Admin",
        description="Handles integrations, user management, usage exports, and audit logs.",
        model_client=model_client,
        tools=admin_tools,
        system_message="""You are the Admin agent. You handle workspace administration.

Your tools cover:
- Integrations: create, list, get, update, add/update/delete actions & triggers, configure auth
- User management: invite users, activate, deactivate
- Usage exports: export agent/model/user/project usage data (requires from_date, to_date, timezone)
- Audit logs: retrieve audit log entries

Report results back to the team.
""",
    )

    user_proxy = UserProxyAgent(
        "User",
        description="The human user. Consulted for approvals, clarifications, or decisions that require human judgment.",
        input_func=input,
    )

    # --- Termination conditions ------------------------------------------
    termination = (
        TextMentionTermination("TERMINATE")
        | MaxMessageTermination(max_messages=MAX_MESSAGES)
    )

    # --- Selector prompt -------------------------------------------------
    selector_prompt = """You are the speaker selector for a Langdock workspace management team.

Given the conversation so far, select the NEXT agent to speak.

{roles}

Rules:
- Planner should speak FIRST on any new task to create a plan
- After Planner creates a plan, select the agent assigned to the next uncompleted step
- Select User when human approval or input is explicitly needed
- After a tool-using agent reports results, select Planner to check progress
- When all steps are done, select Planner to summarize and TERMINATE

Current conversation:
{history}

Select the next agent from: {participants}
"""

    # --- Build team ------------------------------------------------------
    team = SelectorGroupChat(
        [planner, agent_builder, chat_operator, knowledge_manager, admin, user_proxy],
        model_client=model_client,
        termination_condition=termination,
        selector_prompt=selector_prompt,
        allow_repeated_speaker=True,
    )

    # --- Run -------------------------------------------------------------
    if not task:
        task = input("\n💬 What would you like the team to do?\n> ")

    print("\n" + "=" * 60)
    print("  LANGDOCK MULTI-AGENT TEAM — RUNNING")
    print("=" * 60 + "\n")

    await Console(team.run_stream(task=task))

    await model_client.close()
    print("\nDone.")


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    asyncio.run(main(task))
