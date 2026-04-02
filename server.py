#!/usr/bin/env python3
"""
Langdock MCP Server – vollstaendiger MCP Server fuer die Langdock API.

Deckt ab: Agents, Completions, Knowledge Folders, Integrations,
Embeddings, User Management, Usage Export, Audit Logs.

Starten:  LANGDOCK_API_KEY=xxx python server.py
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator
from mcp.server.fastmcp import FastMCP, Context

load_dotenv()

from langdock_client import LangdockClient, handle_api_error

# ---------------------------------------------------------------------------
# Lifespan – shared client across all tool calls
# ---------------------------------------------------------------------------
@asynccontextmanager
async def app_lifespan(app):
    client = LangdockClient()
    yield {"client": client}


mcp = FastMCP("langdock_mcp", lifespan=app_lifespan)


def _get_client(ctx) -> LangdockClient:
    return ctx.request_context.lifespan_state["client"]


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


# =====================================================================
# AGENT TOOLS
# =====================================================================

class AgentCreateInput(BaseModel):
    """Input for creating a Langdock agent."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(..., description="Agent name (1-80 chars)", min_length=1, max_length=80)
    description: Optional[str] = Field(default=None, description="Agent description (max 500 chars)", max_length=500)
    emoji: Optional[str] = Field(default=None, description="Emoji icon (max 16 chars)", max_length=16)
    instruction: Optional[str] = Field(default=None, description="System prompt / instructions (max 40000 chars)", max_length=40000)
    model: Optional[str] = Field(default=None, description="Model ID (e.g. 'gpt-5', 'claude-sonnet-4-20250514'). Uses workspace default if omitted.")
    creativity: Optional[float] = Field(default=None, description="Temperature 0-1 (default 0.3)", ge=0.0, le=1.0)
    input_type: Optional[str] = Field(default=None, description="'PROMPT' or 'STRUCTURED'")
    conversation_starters: Optional[List[str]] = Field(default=None, description="Up to 20 starter prompts", max_length=20)
    web_search: Optional[bool] = Field(default=None, description="Enable web search capability")
    image_generation: Optional[bool] = Field(default=None, description="Enable image generation")
    data_analyst: Optional[bool] = Field(default=None, description="Enable data analyst / code interpreter")
    canvas: Optional[bool] = Field(default=None, description="Enable canvas capability")


@mcp.tool(
    name="langdock_agent_create",
    annotations={"title": "Create Agent", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_agent_create(params: AgentCreateInput, ctx: Context) -> str:
    """Create a new Langdock AI agent with custom instructions, model, and capabilities.

    Returns the full agent object including its ID.
    """
    try:
        body: Dict[str, Any] = {"name": params.name}
        for key in ("description", "emoji", "instruction", "model", "creativity", "web_search", "image_generation", "data_analyst", "canvas"):
            val = getattr(params, key, None)
            if val is not None:
                # API uses camelCase
                api_key = {
                    "input_type": "inputType",
                    "conversation_starters": "conversationStarters",
                    "web_search": "webSearch",
                    "image_generation": "imageGeneration",
                    "data_analyst": "dataAnalyst",
                }.get(key, key)
                body[api_key] = val
        if params.input_type is not None:
            body["inputType"] = params.input_type
        if params.conversation_starters is not None:
            body["conversationStarters"] = params.conversation_starters
        data = await _get_client(ctx).agent_create(body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class AgentIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    agent_id: str = Field(..., description="The agent UUID", min_length=1)


@mcp.tool(
    name="langdock_agent_get",
    annotations={"title": "Get Agent", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_agent_get(params: AgentIdInput, ctx: Context) -> str:
    """Retrieve full details of an existing Langdock agent by ID."""
    try:
        data = await _get_client(ctx).agent_get(params.agent_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class AgentUpdateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    agent_id: str = Field(..., description="The agent UUID")
    name: Optional[str] = Field(default=None, max_length=80)
    description: Optional[str] = Field(default=None, max_length=500)
    emoji: Optional[str] = Field(default=None, max_length=16)
    instruction: Optional[str] = Field(default=None, max_length=40000)
    model: Optional[str] = Field(default=None)
    creativity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    web_search: Optional[bool] = Field(default=None)
    image_generation: Optional[bool] = Field(default=None)
    data_analyst: Optional[bool] = Field(default=None)
    canvas: Optional[bool] = Field(default=None)


@mcp.tool(
    name="langdock_agent_update",
    annotations={"title": "Update Agent", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_agent_update(params: AgentUpdateInput, ctx: Context) -> str:
    """Update an existing Langdock agent. Only provided fields are changed."""
    try:
        body: Dict[str, Any] = {}
        mapping = {
            "web_search": "webSearch",
            "image_generation": "imageGeneration",
            "data_analyst": "dataAnalyst",
        }
        for key in ("name", "description", "emoji", "instruction", "model", "creativity", "web_search", "image_generation", "data_analyst", "canvas"):
            val = getattr(params, key, None)
            if val is not None:
                body[mapping.get(key, key)] = val
        data = await _get_client(ctx).agent_update(params.agent_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class AgentDisableInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    agent_id: str = Field(..., description="The agent UUID")
    disabled: bool = Field(..., description="True to disable, False to enable")


@mcp.tool(
    name="langdock_agent_disable",
    annotations={"title": "Enable/Disable Agent", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_agent_disable(params: AgentDisableInput, ctx: Context) -> str:
    """Enable or disable a Langdock agent."""
    try:
        data = await _get_client(ctx).agent_disable(params.agent_id, params.disabled)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_agent_list_models",
    annotations={"title": "List Agent Models", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_agent_list_models(ctx: Context) -> str:
    """List all AI models available for Langdock agents (with IDs and regions)."""
    try:
        data = await _get_client(ctx).agent_list_models()
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class AgentUploadAttachmentInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    agent_id: str = Field(..., description="The agent UUID")
    file_path: str = Field(..., description="Absolute local file path to upload")


@mcp.tool(
    name="langdock_agent_upload_attachment",
    annotations={"title": "Upload Agent Attachment", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_agent_upload_attachment(params: AgentUploadAttachmentInput, ctx: Context) -> str:
    """Upload a file attachment to a Langdock agent. Returns the attachment UUID."""
    try:
        data = await _get_client(ctx).agent_upload_attachment(params.agent_id, params.file_path)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class AgentChatInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    agent_id: Optional[str] = Field(default=None, description="Existing agent UUID.")
    messages: str = Field(
        ...,
        description=(
            "JSON array of message objects. Simple format: "
            '[{"role":"user","content":"Hello"}]. '
            "Auto-converts to UIMessage format."
        ),
    )
    stream: Optional[bool] = Field(default=False, description="Enable streaming (default false)")
    max_steps: Optional[int] = Field(default=None, description="Max tool execution steps (1-20)", ge=1, le=20)


def _ensure_ui_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert simple {role, content} messages to UIMessage format if needed."""
    import uuid as _uuid
    converted = []
    for msg in messages:
        if "parts" in msg and "id" in msg:
            converted.append(msg)  # already UIMessage format
        else:
            converted.append({
                "id": msg.get("id", str(_uuid.uuid4())),
                "role": msg.get("role", "user"),
                "parts": [{"type": "text", "text": msg.get("content", "")}],
            })
    return converted


@mcp.tool(
    name="langdock_agent_chat",
    annotations={"title": "Chat with Agent", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_agent_chat(params: AgentChatInput, ctx: Context) -> str:
    """Send messages to a Langdock agent and get a response.

    Accepts both simple messages ({role, content}) and UIMessage format
    ({id, role, parts}). Simple messages are auto-converted.
    """
    try:
        msgs = json.loads(params.messages) if isinstance(params.messages, str) else params.messages
        body: Dict[str, Any] = {"messages": _ensure_ui_messages(msgs)}
        if params.agent_id:
            body["agentId"] = params.agent_id
        if params.stream is not None:
            body["stream"] = params.stream
        if params.max_steps is not None:
            body["maxSteps"] = params.max_steps
        data = await _get_client(ctx).agent_chat(body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# COMPLETION TOOLS
# =====================================================================

class CompletionInput(BaseModel):
    """Generic completion request body."""
    model_config = ConfigDict(extra="allow")
    model: str = Field(..., description="Model ID (e.g. 'gpt-5', 'claude-sonnet-4-20250514', 'gemini-2.5-pro')")
    messages: str = Field(..., description='JSON array of messages, e.g. [{"role":"user","content":"Hello"}]')
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: Optional[bool] = Field(default=False)


def _completion_body(params: CompletionInput) -> Dict[str, Any]:
    msgs = json.loads(params.messages) if isinstance(params.messages, str) else params.messages
    body: Dict[str, Any] = {"model": params.model, "messages": msgs}
    if params.temperature is not None:
        body["temperature"] = params.temperature
    if params.max_tokens is not None:
        body["max_tokens"] = params.max_tokens
    if params.stream is not None:
        body["stream"] = params.stream
    # pass through extra fields
    extras = params.model_dump(exclude={"model", "messages", "temperature", "max_tokens", "stream"}, exclude_none=True)
    body.update(extras)
    return body


@mcp.tool(
    name="langdock_completion_openai",
    annotations={"title": "OpenAI Completion", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_completion_openai(params: CompletionInput, ctx: Context) -> str:
    """Run an OpenAI-compatible chat completion through Langdock (GDPR-compliant EU proxy)."""
    try:
        data = await _get_client(ctx).completion_openai(_completion_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_completion_anthropic",
    annotations={"title": "Anthropic Completion", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_completion_anthropic(params: CompletionInput, ctx: Context) -> str:
    """Run an Anthropic Messages API completion through Langdock (GDPR-compliant EU proxy)."""
    try:
        data = await _get_client(ctx).completion_anthropic(_completion_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class GoogleCompletionInput(BaseModel):
    """Google Gemini completion – uses native Gemini API format."""
    model_config = ConfigDict(extra="allow")
    model: str = Field(..., description="Model ID without 'models/' prefix (e.g. 'gemini-2.5-pro', 'gemini-2.5-flash')")
    contents: str = Field(..., description='Gemini contents JSON array, e.g. [{"role":"user","parts":[{"text":"Hello"}]}]')
    stream: Optional[bool] = Field(default=False, description="Use streamGenerateContent")


@mcp.tool(
    name="langdock_completion_google",
    annotations={"title": "Google Gemini Completion", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_completion_google(params: GoogleCompletionInput, ctx: Context) -> str:
    """Run a Google Gemini completion through Langdock (GDPR-compliant EU proxy).

    Uses native Gemini API format: contents=[{role:'user', parts:[{text:'Hello'}]}]
    """
    try:
        contents = json.loads(params.contents) if isinstance(params.contents, str) else params.contents
        body = {"contents": contents}
        extras = params.model_dump(exclude={"model", "contents", "stream"}, exclude_none=True)
        body.update(extras)
        data = await _get_client(ctx).completion_google(params.model, body, stream=params.stream or False)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_completion_mistral",
    annotations={"title": "Mistral/Codestral Completion", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_completion_mistral(params: CompletionInput, ctx: Context) -> str:
    """Run a Mistral/Codestral completion through Langdock (GDPR-compliant EU proxy)."""
    try:
        data = await _get_client(ctx).completion_mistral(_completion_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# EMBEDDING TOOL
# =====================================================================

class EmbeddingInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    model: str = Field(..., description="Embedding model ID (e.g. 'text-embedding-3-small')")
    input: str = Field(..., description="Text string to embed")


@mcp.tool(
    name="langdock_embedding_create",
    annotations={"title": "Create Embeddings", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_embedding_create(params: EmbeddingInput, ctx: Context) -> str:
    """Create vector embeddings via Langdock's OpenAI-compatible endpoint."""
    try:
        data = await _get_client(ctx).embedding_create({"model": params.model, "input": params.input})
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# KNOWLEDGE FOLDER TOOLS
# =====================================================================

class KnowledgeFolderIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    folder_id: str = Field(..., description="Knowledge folder UUID")


@mcp.tool(
    name="langdock_knowledge_list_files",
    annotations={"title": "List Knowledge Files", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_knowledge_list_files(params: KnowledgeFolderIdInput, ctx: Context) -> str:
    """List all files in a Langdock knowledge folder."""
    try:
        data = await _get_client(ctx).knowledge_list_files(params.folder_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class KnowledgeUploadInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    folder_id: str = Field(..., description="Knowledge folder UUID")
    file_path: str = Field(..., description="Absolute local file path (PDF, DOCX, TXT, MD, HTML, CSV, PPTX)")
    url: Optional[str] = Field(default=None, description="Optional source URL for the file")


@mcp.tool(
    name="langdock_knowledge_upload_file",
    annotations={"title": "Upload Knowledge File", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_knowledge_upload_file(params: KnowledgeUploadInput, ctx: Context) -> str:
    """Upload a file (max 256 MB) to a Langdock knowledge folder for RAG."""
    try:
        data = await _get_client(ctx).knowledge_upload_file(params.folder_id, params.file_path, params.url)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class KnowledgeFileIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    folder_id: str = Field(..., description="Knowledge folder UUID")
    file_id: str = Field(..., description="File UUID within the folder")


@mcp.tool(
    name="langdock_knowledge_delete_file",
    annotations={"title": "Delete Knowledge File", "readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_knowledge_delete_file(params: KnowledgeFileIdInput, ctx: Context) -> str:
    """Delete a file from a Langdock knowledge folder."""
    try:
        data = await _get_client(ctx).knowledge_delete_file(params.folder_id, params.file_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    folder_id: str = Field(..., description="Knowledge folder UUID")
    query: str = Field(..., description="Semantic search query", min_length=1)
    limit: Optional[int] = Field(default=10, description="Max results", ge=1, le=100)


@mcp.tool(
    name="langdock_knowledge_search",
    annotations={"title": "Search Knowledge Folder", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_knowledge_search(params: KnowledgeSearchInput, ctx: Context) -> str:
    """Perform semantic search across a Langdock knowledge folder."""
    try:
        body = {"query": params.query}
        if params.limit:
            body["limit"] = params.limit
        data = await _get_client(ctx).knowledge_search(params.folder_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# INTEGRATION TOOLS
# =====================================================================

class IntegrationCreateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    name: str = Field(..., description="Integration name", min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, description="Integration description")


@mcp.tool(
    name="langdock_integration_create",
    annotations={"title": "Create Integration", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_integration_create(params: IntegrationCreateInput, ctx: Context) -> str:
    """Create a new custom integration in Langdock."""
    try:
        data = await _get_client(ctx).integration_create(params.model_dump(exclude_none=True))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_integration_list",
    annotations={"title": "List Integrations", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_list(ctx: Context) -> str:
    """List all integrations in the Langdock workspace."""
    try:
        data = await _get_client(ctx).integration_list()
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    integration_id: str = Field(..., description="Integration UUID")


@mcp.tool(
    name="langdock_integration_get",
    annotations={"title": "Get Integration", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_get(params: IntegrationIdInput, ctx: Context) -> str:
    """Retrieve details of a specific Langdock integration."""
    try:
        data = await _get_client(ctx).integration_get(params.integration_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationUpdateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    name: Optional[str] = Field(default=None)
    description: Optional[str] = Field(default=None)


@mcp.tool(
    name="langdock_integration_update",
    annotations={"title": "Update Integration", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_update(params: IntegrationUpdateInput, ctx: Context) -> str:
    """Update an existing Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_update(params.integration_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationActionInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    name: str = Field(..., description="Action name")
    description: Optional[str] = Field(default=None)


@mcp.tool(
    name="langdock_integration_add_action",
    annotations={"title": "Add Integration Action", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_integration_add_action(params: IntegrationActionInput, ctx: Context) -> str:
    """Add a new action to a Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_add_action(params.integration_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationActionUpdateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    action_id: str = Field(..., description="Action UUID")
    name: Optional[str] = Field(default=None)
    description: Optional[str] = Field(default=None)


@mcp.tool(
    name="langdock_integration_update_action",
    annotations={"title": "Update Integration Action", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_update_action(params: IntegrationActionUpdateInput, ctx: Context) -> str:
    """Update an action in a Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id", "action_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_update_action(params.integration_id, params.action_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationActionDeleteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    integration_id: str = Field(..., description="Integration UUID")
    action_id: str = Field(..., description="Action UUID")


@mcp.tool(
    name="langdock_integration_delete_action",
    annotations={"title": "Delete Integration Action", "readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_delete_action(params: IntegrationActionDeleteInput, ctx: Context) -> str:
    """Delete an action from a Langdock integration."""
    try:
        data = await _get_client(ctx).integration_delete_action(params.integration_id, params.action_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationTriggerInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    name: str = Field(..., description="Trigger name")
    description: Optional[str] = Field(default=None)


@mcp.tool(
    name="langdock_integration_add_trigger",
    annotations={"title": "Add Integration Trigger", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_integration_add_trigger(params: IntegrationTriggerInput, ctx: Context) -> str:
    """Add a new trigger to a Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_add_trigger(params.integration_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationTriggerUpdateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    trigger_id: str = Field(..., description="Trigger UUID")
    name: Optional[str] = Field(default=None)
    description: Optional[str] = Field(default=None)


@mcp.tool(
    name="langdock_integration_update_trigger",
    annotations={"title": "Update Integration Trigger", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_update_trigger(params: IntegrationTriggerUpdateInput, ctx: Context) -> str:
    """Update a trigger in a Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id", "trigger_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_update_trigger(params.integration_id, params.trigger_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationTriggerDeleteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    integration_id: str = Field(..., description="Integration UUID")
    trigger_id: str = Field(..., description="Trigger UUID")


@mcp.tool(
    name="langdock_integration_delete_trigger",
    annotations={"title": "Delete Integration Trigger", "readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_delete_trigger(params: IntegrationTriggerDeleteInput, ctx: Context) -> str:
    """Delete a trigger from a Langdock integration."""
    try:
        data = await _get_client(ctx).integration_delete_trigger(params.integration_id, params.trigger_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class IntegrationAuthInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    integration_id: str = Field(..., description="Integration UUID")
    auth_type: Optional[str] = Field(default=None, description="Auth type (e.g. 'oauth2', 'api_key', 'basic')")


@mcp.tool(
    name="langdock_integration_configure_auth",
    annotations={"title": "Configure Integration Auth", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_integration_configure_auth(params: IntegrationAuthInput, ctx: Context) -> str:
    """Configure authentication for a Langdock integration."""
    try:
        body = params.model_dump(exclude={"integration_id"}, exclude_none=True)
        data = await _get_client(ctx).integration_configure_auth(params.integration_id, body)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# USER MANAGEMENT TOOLS
# =====================================================================

class UserInviteInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")
    emails: List[str] = Field(..., description="List of email addresses to invite", min_length=1)
    role: Optional[str] = Field(default=None, description="Role for invited users (e.g. 'member', 'admin')")


@mcp.tool(
    name="langdock_user_invite",
    annotations={"title": "Invite Users", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def langdock_user_invite(params: UserInviteInput, ctx: Context) -> str:
    """Invite users to the Langdock workspace by email."""
    try:
        data = await _get_client(ctx).user_invite(params.model_dump(exclude_none=True))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


class UserIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    user_id: str = Field(..., description="User UUID")


@mcp.tool(
    name="langdock_user_activate",
    annotations={"title": "Activate User", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_user_activate(params: UserIdInput, ctx: Context) -> str:
    """Activate a user in the Langdock workspace."""
    try:
        data = await _get_client(ctx).user_activate(params.user_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_user_deactivate",
    annotations={"title": "Deactivate User", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_user_deactivate(params: UserIdInput, ctx: Context) -> str:
    """Deactivate a user in the Langdock workspace."""
    try:
        data = await _get_client(ctx).user_deactivate(params.user_id)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# USAGE EXPORT TOOLS
# =====================================================================

class UsageExportInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    from_date: str = Field(..., description="Start datetime ISO 8601 (e.g. '2025-01-01T00:00:00.000')")
    to_date: str = Field(..., description="End datetime ISO 8601 (e.g. '2025-12-31T23:59:59.999')")
    timezone: str = Field(default="UTC", description="Timezone (e.g. 'UTC', 'Europe/Berlin')")


def _usage_body(params: UsageExportInput) -> Dict[str, Any]:
    return {
        "from": {"date": params.from_date, "timezone": params.timezone},
        "to": {"date": params.to_date, "timezone": params.timezone},
    }


@mcp.tool(
    name="langdock_usage_agents",
    annotations={"title": "Agent Usage Export", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_usage_agents(params: UsageExportInput, ctx: Context) -> str:
    """Export agent usage data from Langdock (token counts, costs)."""
    try:
        data = await _get_client(ctx).usage_agents(_usage_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_usage_models",
    annotations={"title": "Model Usage Export", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_usage_models(params: UsageExportInput, ctx: Context) -> str:
    """Export model usage data from Langdock (per-model token counts)."""
    try:
        data = await _get_client(ctx).usage_models(_usage_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_usage_users",
    annotations={"title": "User Usage Export", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_usage_users(params: UsageExportInput, ctx: Context) -> str:
    """Export per-user usage data from Langdock."""
    try:
        data = await _get_client(ctx).usage_users(_usage_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


@mcp.tool(
    name="langdock_usage_projects",
    annotations={"title": "Project Usage Export", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_usage_projects(params: UsageExportInput, ctx: Context) -> str:
    """Export per-project usage data from Langdock."""
    try:
        data = await _get_client(ctx).usage_projects(_usage_body(params))
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# AUDIT LOG TOOL
# =====================================================================

class AuditLogInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    start_date: Optional[str] = Field(default=None, description="Start date (ISO 8601)")
    end_date: Optional[str] = Field(default=None, description="End date (ISO 8601)")
    limit: Optional[int] = Field(default=None, ge=1)
    offset: Optional[int] = Field(default=None, ge=0)
    user_id: Optional[str] = Field(default=None, description="Filter by user UUID")
    action: Optional[str] = Field(default=None, description="Filter by action type")


@mcp.tool(
    name="langdock_audit_logs",
    annotations={"title": "Audit Logs", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def langdock_audit_logs(params: AuditLogInput, ctx: Context) -> str:
    """Retrieve paginated audit log entries from Langdock."""
    try:
        p: Dict[str, Any] = {}
        if params.start_date:
            p["startDate"] = params.start_date
        if params.end_date:
            p["endDate"] = params.end_date
        if params.limit is not None:
            p["limit"] = params.limit
        if params.offset is not None:
            p["offset"] = params.offset
        if params.user_id:
            p["userId"] = params.user_id
        if params.action:
            p["action"] = params.action
        data = await _get_client(ctx).audit_logs(p or None)
        return _json(data)
    except Exception as e:
        return handle_api_error(e)


# =====================================================================
# ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    mcp.run()
