"""
OpenAI LLM Provider implementation.
"""

import json
from typing import Dict, List, Optional, Any, AsyncIterator, Tuple
from openai import AsyncOpenAI

from .base import BaseLLMProvider
from ..utils import get_logger, settings

logger = get_logger(__name__)

def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Best-effort attribute/dict access."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_response_text(resp: Any) -> str:
    """
    Extract text from a Responses API response object.
    Works across SDK versions by using duck-typing.
    """
    # New SDK convenience property
    text = _get_attr(resp, "output_text")
    if isinstance(text, str) and text:
        return text

    # Fallback: concatenate output_text items if present
    output = _get_attr(resp, "output", []) or []
    chunks: List[str] = []
    for item in output:
        t = _get_attr(item, "type")
        if t in ("output_text", "message"):
            content = _get_attr(item, "content", None)
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                for c in content:
                    if _get_attr(c, "type") == "output_text":
                        chunks.append(_get_attr(c, "text", "") or "")
    return "".join(chunks).strip()


def _extract_response_tool_calls(resp: Any) -> List[Dict[str, Any]]:
    """
    Extract function/tool calls from a Responses API response.
    Returns: [{"name": str, "arguments": dict}, ...]
    """
    calls: List[Dict[str, Any]] = []
    output = _get_attr(resp, "output", []) or []
    for item in output:
        t = _get_attr(item, "type")
        # Common type name used by Responses API for tool calls
        if t in ("function_call", "tool_call"):
            name = _get_attr(item, "name") or _get_attr(_get_attr(item, "function", {}), "name")
            args_raw = _get_attr(item, "arguments") or _get_attr(_get_attr(item, "function", {}), "arguments")
            args: Dict[str, Any] = {}
            if isinstance(args_raw, str) and args_raw.strip():
                try:
                    args = json.loads(args_raw)
                except Exception:
                    args = {}
            elif isinstance(args_raw, dict):
                args = args_raw
            if name:
                calls.append({"name": name, "arguments": args})
    return calls


def _convert_tools_for_responses(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert Chat Completions style tools schema into Responses API style.

    Chat style (current registry):
      {"type":"function","function":{"name":...,"description":...,"parameters":...}}

    Responses style (required for gpt-5.2):
      {"type":"function","name":...,"description":...,"parameters":...}
    """
    converted: List[Dict[str, Any]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        t_type = t.get("type")
        if t_type != "function":
            # Keep unknown tool types as-is
            converted.append(t)
            continue

        fn = t.get("function")
        if isinstance(fn, dict):
            converted.append({
                "type": "function",
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        else:
            # Already in Responses format?
            if "name" in t and "parameters" in t:
                converted.append(t)
            else:
                converted.append(t)
    # Drop any malformed entries lacking name
    return [x for x in converted if not (x.get("type") == "function" and not x.get("name"))]


def _chat_token_kwargs(model: str, max_tokens: Optional[int]) -> Dict[str, Any]:
    """
    gpt-5.* models reject max_tokens in chat.completions; they require max_completion_tokens.
    """
    if max_tokens is None:
        return {}
    if (model or "").startswith("gpt-5"):
        return {"max_completion_tokens": max_tokens}
    return {"max_tokens": max_tokens}


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API provider."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ):
        """
        Initialize OpenAI provider.
        
        Args:
            api_key: OpenAI API key (defaults to settings)
            model: Model name (defaults to settings)
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
        """
        super().__init__(
            model=model or settings.openai_model,
            temperature=temperature or settings.openai_temperature,
            max_tokens=max_tokens or settings.openai_max_tokens
        )
        
        self.client = AsyncOpenAI(api_key=api_key or settings.openai_api_key)
        logger.info(f"Initialized OpenAI provider with model: {self.model}")
    
    async def generate(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> str:
        """
        Generate a response using OpenAI API.
        
        Args:
            prompt: User prompt
            system_message: Optional system message
            history: Optional conversation history
            **kwargs: Additional OpenAI parameters
        
        Returns:
            Generated text
        """
        messages = self.format_messages(prompt, system_message, history)

        # Prefer Responses API (official recommended)
        try:
            extra = {}
            # Allow a small set of safe pass-through kwargs for Responses
            # JSON schema formatting is provided via `text={format: ...}` in SDK 2.7.1
            if "json_schema" in kwargs and isinstance(kwargs["json_schema"], dict):
                js = kwargs["json_schema"]
                extra["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": js.get("name", "json_output"),
                        "schema": js.get("schema", {"type": "object"}),
                        "strict": bool(js.get("strict", True)),
                    }
                }
            resp = await self.client.responses.create(
                model=self.model,
                input=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_output_tokens=kwargs.get("max_tokens", self.max_tokens),
                **extra,
            )
            content = _extract_response_text(resp)
            logger.debug(f"Generated response: {content[:100]}...")
            return content
        except Exception as e:
            # Fallback to chat.completions for maximum compatibility
            logger.warning(f"Responses API failed, falling back to chat.completions: {e}")
            token_kw = _chat_token_kwargs(self.model, kwargs.get("max_tokens", self.max_tokens))
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                **token_kw,
                **{k: v for k, v in kwargs.items() if k not in ["temperature", "max_tokens", "json_schema"]}
            )
            content = response.choices[0].message.content
            logger.debug(f"Generated response (fallback): {content[:100]}...")
            return content
    
    async def generate_with_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate with tool calling support.
        
        Args:
            prompt: User prompt
            tools: List of tool definitions
            system_message: Optional system message
            history: Optional conversation history
            **kwargs: Additional parameters
        
        Returns:
            Dict with 'content', 'tool_calls', and 'finish_reason'
        """
        messages = self.format_messages(prompt, system_message, history)

        # Prefer Responses API
        try:
            tools_responses = _convert_tools_for_responses(tools)
            resp = await self.client.responses.create(
                model=self.model,
                input=messages,
                tools=tools_responses,
                tool_choice="auto",
                temperature=kwargs.get("temperature", self.temperature),
                max_output_tokens=kwargs.get("max_tokens", self.max_tokens),
            )

            content = _extract_response_text(resp)
            tool_calls = _extract_response_tool_calls(resp)
            if tool_calls:
                logger.info(f"Tool calls requested: {[tc['name'] for tc in tool_calls]}")

            return {
                "content": content,
                "finish_reason": _get_attr(resp, "status", None),
                "tool_calls": tool_calls
            }

        except Exception as e:
            logger.warning(f"Responses API failed for tools, falling back to chat.completions: {e}")
            token_kw = _chat_token_kwargs(self.model, kwargs.get("max_tokens", self.max_tokens))
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=kwargs.get("temperature", self.temperature),
                **token_kw,
            )

            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason

            result = {
                "content": message.content,
                "finish_reason": finish_reason,
                "tool_calls": []
            }

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    result["tool_calls"].append({
                        "id": tool_call.id,
                        "name": tool_call.function.name,
                        "arguments": json.loads(tool_call.function.arguments)
                    })
                logger.info(f"Tool calls requested (fallback): {[tc['name'] for tc in result['tool_calls']]}")

            return result

    async def generate_stream(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream response content deltas using OpenAI streaming.
        Yields incremental text chunks.
        """
        messages = self.format_messages(prompt, system_message, history)

        # Prefer Responses API streaming
        try:
            stream = await self.client.responses.create(
                model=self.model,
                input=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_output_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            )

            async for event in stream:
                et = _get_attr(event, "type")
                # Typical delta event types
                if et in ("response.output_text.delta", "response.text.delta"):
                    delta = _get_attr(event, "delta", "") or _get_attr(event, "text", "")
                    if delta:
                        yield delta
                elif et in ("response.output_text.done", "response.text.done"):
                    # nothing to yield; done signal
                    continue

        except Exception as e:
            logger.warning(f"Responses stream failed, falling back to chat.completions stream: {e}")
            token_kw = _chat_token_kwargs(self.model, kwargs.get("max_tokens", self.max_tokens))
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                **token_kw,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                text = getattr(delta, "content", None) or ""
                if text:
                    yield text

