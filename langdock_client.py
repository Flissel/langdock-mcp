"""
Async HTTP client for the Langdock API.

Handles authentication, error formatting, and provides methods
for every Langdock API endpoint (agents, completions, knowledge,
integrations, users, usage, embeddings).

All paths verified against https://docs.langdock.com/llms.txt (April 2026).
"""

from __future__ import annotations

import os
import json
import uuid
from typing import Any, Dict, List, Optional

import httpx

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "https://api.langdock.com"
DEFAULT_REGION = "eu"
REQUEST_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------
def handle_api_error(exc: Exception) -> str:
    """Return a human-readable, actionable error string."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        try:
            body = exc.response.json()
            detail = body.get("message") or body.get("error") or json.dumps(body)
        except Exception:
            detail = exc.response.text[:500]
        messages = {
            400: f"Bad request – {detail}. Check parameter names/types.",
            401: "Authentication failed – verify your LANGDOCK_API_KEY.",
            403: "Permission denied – your API key may lack the required scope.",
            404: f"Resource not found – {detail}",
            429: "Rate limit hit (500 req/min). Wait a moment and retry.",
        }
        return messages.get(status, f"HTTP {status}: {detail}")
    if isinstance(exc, httpx.TimeoutException):
        return "Request timed out. Try again or increase timeout."
    return f"Unexpected error ({type(exc).__name__}): {exc}"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class LangdockClient:
    """Thin async wrapper around the Langdock REST API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("LANGDOCK_API_KEY", "")
        self.base_url = (base_url or os.environ.get("LANGDOCK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.region = region or os.environ.get("LANGDOCK_REGION", DEFAULT_REGION)
        if not self.api_key:
            raise ValueError(
                "LANGDOCK_API_KEY is required. Set it as an environment variable "
                "or pass api_key= to LangdockClient()."
            )

    # ------ internal helpers ------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        files: Optional[Any] = None,
        headers_override: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute an HTTP request and return parsed JSON."""
        url = f"{self.base_url}{path}"
        hdrs = headers_override or self._headers()
        if files:
            hdrs.pop("Content-Type", None)  # let httpx set multipart boundary

        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.request(
                method,
                url,
                headers=hdrs,
                json=json_body if not files else None,
                params=params,
                files=files,
            )
            resp.raise_for_status()
            if resp.status_code == 204:
                return {"status": "success"}
            return resp.json()

    # ======================================================================
    # AGENTS
    # Paths: POST /agent/v1/create, GET /agent/v1/get?agentId=,
    #         PATCH /agent/v1/update, PATCH /agent/v1/disable,
    #         GET /agent/v1/models, POST /agent/v1/chat/completions
    # ======================================================================
    async def agent_create(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", "/agent/v1/create", json_body=data)

    async def agent_get(self, agent_id: str) -> Dict[str, Any]:
        return await self._request("GET", "/agent/v1/get", params={"agentId": agent_id})

    async def agent_update(self, agent_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        body = {**data, "agentId": agent_id}
        return await self._request("PATCH", "/agent/v1/update", json_body=body)

    async def agent_disable(self, agent_id: str, disabled: bool) -> Dict[str, Any]:
        return await self._request("PATCH", "/agent/v1/disable", json_body={"agentId": agent_id, "disabled": disabled})

    async def agent_list_models(self) -> Dict[str, Any]:
        return await self._request("GET", "/agent/v1/models")

    async def agent_upload_attachment(self, agent_id: str, file_path: str) -> Dict[str, Any]:
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "application/octet-stream")}
            return await self._request(
                "POST",
                f"/attachment/v1/upload",
                files=files,
                headers_override={"Authorization": f"Bearer {self.api_key}"},
            )

    async def agent_chat(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Chat with an agent. Messages must use UIMessage format:
        {id: str, role: str, parts: [{type: "text", text: str}]}
        """
        return await self._request("POST", "/agent/v1/chat/completions", json_body=data)

    # ======================================================================
    # COMPLETIONS  (provider-specific, region-aware)
    # Paths include /{region}/ segment: /openai/eu/v1/chat/completions
    # ======================================================================
    async def completion_openai(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/openai/{self.region}/v1/chat/completions", json_body=data)

    async def completion_anthropic(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/anthropic/{self.region}/v1/messages", json_body=data)

    async def completion_google(self, model: str, data: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
        action = "streamGenerateContent" if stream else "generateContent"
        return await self._request("POST", f"/google/{self.region}/v1beta/models/{model}:{action}", json_body=data)

    async def completion_mistral(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/mistral/{self.region}/v1/fim/completions", json_body=data)

    # ======================================================================
    # EMBEDDINGS  – /openai/{region}/v1/embeddings
    # ======================================================================
    async def embedding_create(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/openai/{self.region}/v1/embeddings", json_body=data)

    # ======================================================================
    # KNOWLEDGE FOLDERS
    # ======================================================================
    async def knowledge_list_files(self, folder_id: str) -> Dict[str, Any]:
        return await self._request("GET", f"/knowledge-folders/v1/{folder_id}/files")

    async def knowledge_upload_file(self, folder_id: str, file_path: str, url: Optional[str] = None) -> Dict[str, Any]:
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "application/octet-stream")}
            return await self._request(
                "POST",
                f"/knowledge-folders/v1/{folder_id}/files",
                files=files,
                headers_override={"Authorization": f"Bearer {self.api_key}"},
            )

    async def knowledge_update_file(self, folder_id: str, file_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("PATCH", f"/knowledge-folders/v1/{folder_id}/files/{file_id}", json_body=data)

    async def knowledge_delete_file(self, folder_id: str, file_id: str) -> Dict[str, Any]:
        return await self._request("DELETE", f"/knowledge-folders/v1/{folder_id}/files/{file_id}")

    async def knowledge_search(self, folder_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/knowledge-folders/v1/{folder_id}/search", json_body=data)

    # ======================================================================
    # INTEGRATIONS
    # Paths: /integrations/v1/get, /integrations/v1/create, etc.
    # ======================================================================
    async def integration_create(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", "/integrations/v1/create", json_body=data)

    async def integration_list(self) -> Dict[str, Any]:
        return await self._request("GET", "/integrations/v1/get")

    async def integration_get(self, integration_id: str) -> Dict[str, Any]:
        return await self._request("GET", f"/integrations/v1/{integration_id}")

    async def integration_update(self, integration_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("PATCH", f"/integrations/v1/{integration_id}", json_body=data)

    async def integration_add_action(self, integration_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/integrations/v1/{integration_id}/actions/create", json_body=data)

    async def integration_update_action(self, integration_id: str, action_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("PUT", f"/integrations/v1/{integration_id}/actions/{action_id}", json_body=data)

    async def integration_delete_action(self, integration_id: str, action_id: str) -> Dict[str, Any]:
        return await self._request("DELETE", f"/integrations/v1/{integration_id}/actions/{action_id}")

    async def integration_add_trigger(self, integration_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", f"/integrations/v1/{integration_id}/triggers/create", json_body=data)

    async def integration_update_trigger(self, integration_id: str, trigger_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("PUT", f"/integrations/v1/{integration_id}/triggers/{trigger_id}", json_body=data)

    async def integration_delete_trigger(self, integration_id: str, trigger_id: str) -> Dict[str, Any]:
        return await self._request("DELETE", f"/integrations/v1/{integration_id}/triggers/{trigger_id}")

    async def integration_configure_auth(self, integration_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("PATCH", f"/integrations/v1/{integration_id}/auth", json_body=data)

    # ======================================================================
    # USER MANAGEMENT  – /user-management/v1/invite
    # ======================================================================
    async def user_invite(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self._request("POST", "/user-management/v1/invite", json_body=data)

    async def user_activate(self, user_id: str) -> Dict[str, Any]:
        return await self._request("POST", f"/user-management/v1/{user_id}/activate")

    async def user_deactivate(self, user_id: str) -> Dict[str, Any]:
        return await self._request("POST", f"/user-management/v1/{user_id}/deactivate")

    # ======================================================================
    # USAGE EXPORT  – POST /export/{dataType}
    # ======================================================================
    async def usage_agents(self, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self._request("POST", "/export/agents", json_body=data or {})

    async def usage_models(self, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self._request("POST", "/export/models", json_body=data or {})

    async def usage_users(self, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self._request("POST", "/export/users", json_body=data or {})

    async def usage_projects(self, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return await self._request("POST", "/export/projects", json_body=data or {})
