"""
OpenAI LLM Provider implementation.
"""

import json
from typing import Dict, List, Optional, Any, AsyncIterator
from openai import AsyncOpenAI

from .base import BaseLLMProvider
from ..utils import get_logger, settings

logger = get_logger(__name__)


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
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                **{k: v for k, v in kwargs.items() if k not in ["temperature", "max_tokens"]}
            )
            
            content = response.choices[0].message.content
            logger.debug(f"Generated response: {content[:100]}...")
            return content
        
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
    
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
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            
            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason
            
            result = {
                "content": message.content,
                "finish_reason": finish_reason,
                "tool_calls": []
            }
            
            # Parse tool calls if present
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    result["tool_calls"].append({
                        "id": tool_call.id,
                        "name": tool_call.function.name,
                        "arguments": json.loads(tool_call.function.arguments)
                    })
                logger.info(f"Tool calls requested: {[tc['name'] for tc in result['tool_calls']]}")
            
            return result
        
        except Exception as e:
            logger.error(f"OpenAI API error with tools: {e}")
            raise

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

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                text = getattr(delta, "content", None) or ""
                if text:
                    yield text

        except Exception as e:
            logger.error(f"OpenAI API error (stream): {e}")
            raise

