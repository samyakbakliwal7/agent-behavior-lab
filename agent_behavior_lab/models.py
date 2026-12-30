"""ADK model adapters for OpenRouter's free endpoints and offline policies."""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from typing import Any

import httpx
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types
from pydantic import SecretStr

from .llm import LLMError, offline

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
FREE_ROUTER = "openrouter/free"


def free_model(mid: str) -> bool:
    return mid == FREE_ROUTER or bool(re.fullmatch(r"[\w.-]+/[\w.-]+:free", mid))


def messages_for(request: LlmRequest) -> list[dict]:
    """Translate ADK contents, preserving tool call IDs across multi-call turns."""
    messages = []
    system = request.config.system_instruction
    if system:
        if isinstance(system, types.Content):
            system = "".join(p.text or "" for p in system.parts or [])
        messages.append({"role": "system", "content": system})
    for content in request.contents:
        calls, texts = [], []
        for part in content.parts or []:
            if part.function_response:
                result = part.function_response
                value = result.response.get("result", result.response)
                messages.append({"role": "tool", "tool_call_id": result.id,
                                 "content": value if isinstance(value, str) else json.dumps(value)})
            elif part.function_call:
                call = part.function_call
                calls.append({"id": call.id, "type": "function",
                              "function": {"name": call.name, "arguments": json.dumps(call.args or {})}})
            elif part.text and not part.thought:
                texts.append(part.text)
        if calls or texts:
            msg = {"role": "assistant" if content.role == "model" else "user", "content": "".join(texts) or None}
            if calls:
                msg["tool_calls"] = calls
            messages.append(msg)
    return messages


def tools_for(request: LlmRequest) -> list[dict]:
    tools = []
    for tool in request.config.tools or []:
        for fn in tool.function_declarations or []:
            schema = fn.parameters_json_schema
            if schema is None and fn.parameters:
                schema = fn.parameters.model_dump(mode="json", exclude_none=True, by_alias=True)
                # Google Schema uses uppercase type enums, JSON Schema uses lowercase.
                def normalize(node):
                    if isinstance(node, dict):
                        if isinstance(node.get("type"), str):
                            node["type"] = node["type"].lower()
                        for value in node.values():
                            normalize(value)
                    elif isinstance(node, list):
                        for value in node:
                            normalize(value)
                normalize(schema)
            tools.append({"type": "function", "function": {"name": fn.name, "description": fn.description,
                          "parameters": schema or {"type": "object", "properties": {}}}})
    return tools


def response_for(msg, usage, model, finish=None):
    parts, invalid = [], []
    if msg.get("content"):
        parts.append(types.Part(text=msg["content"]))
    for call in msg.get("tool_calls") or []:
        fn = call["function"]
        cid = call.get("id") or f"call_{uuid.uuid4().hex}"
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except (TypeError, ValueError):
            invalid.append(cid)
            args = {}
        parts.append(types.Part(function_call=types.FunctionCall(id=cid, name=fn["name"], args=args)))
    return LlmResponse(content=types.Content(role="model", parts=parts), model_version=model,
                       custom_metadata={"usage": usage, "invalid": invalid, "finish": finish},
                       usage_metadata=types.GenerateContentResponseUsageMetadata(
                           prompt_token_count=usage.get("prompt_tokens", 0),
                           candidates_token_count=usage.get("completion_tokens", 0),
                           total_token_count=usage.get("total_tokens")))


class ScriptedChatModel(BaseLlm):
    model: str = "mock"
    agent: Any

    async def generate_content_async(self, llm_request, stream=False):
        msg, usage = self.agent.chat(self.model, messages_for(llm_request), tools_for(llm_request))
        yield response_for(msg, usage, self.model)


class FreeOpenRouter(BaseLlm):
    model: str = FREE_ROUTER
    api_key: SecretStr
    max_tokens: int = 2000

    async def generate_content_async(self, llm_request, stream=False):
        if offline() or not free_model(self.model):
            raise LLMError("Offline mode or non-free model: refusing OpenRouter request")
        key = self.api_key.get_secret_value()
        if not key:
            raise LLMError("Set OPENROUTER_API_KEY in .env")
        body = {"model": self.model, "messages": messages_for(llm_request), "max_tokens": self.max_tokens,
                "provider": {"max_price": {"prompt": 0, "completion": 0, "request": 0}}}
        tools = tools_for(llm_request)
        if tools:
            body["tools"] = tools
        async with httpx.AsyncClient(timeout=90, follow_redirects=False) as client:
            for attempt in range(4):
                try:
                    result = await client.post(ENDPOINT, headers={"Authorization": f"Bearer {key}"}, json=body)
                except httpx.TransportError:
                    if attempt == 3:
                        raise
                else:
                    if result.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                        break
                await asyncio.sleep(2 ** attempt)
        result.raise_for_status()
        data = result.json()
        if not data.get("choices") or data["choices"][0].get("error"):
            raise LLMError("OpenRouter did not return a completion")
        choice = data["choices"][0]
        yield response_for(choice["message"], data.get("usage") or {}, data.get("model", self.model),
                           choice.get("finish_reason"))


def make_chat_model(model, *, provider, api_key, max_tokens, request_defaults=None):
    if offline() or provider != "openrouter" or not free_model(model["id"]):
        raise LLMError("Only free OpenRouter models are supported online")
    if request_defaults or model.get("extra") or model.get("base_url"):
        raise LLMError("Custom request overrides are disabled for free-only routing")
    if not api_key:
        raise LLMError("Missing OPENROUTER_API_KEY")
    return FreeOpenRouter(model=model["id"], api_key=api_key, max_tokens=max_tokens)


def usage_of(response):
    meta = response.custom_metadata
    usage = meta["usage"]
    return {"prompt_tokens": usage.get("prompt_tokens") or 0,
            "completion_tokens": usage.get("completion_tokens") or 0,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
            "cost": usage.get("cost"), "finish_reason": meta["finish"], "provider": response.model_version}
