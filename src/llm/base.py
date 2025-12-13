"""
Base LLM Provider interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, AsyncIterator


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 2000):
        """
        Initialize the LLM provider.
        
        Args:
            model: Model identifier
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens in response
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_message: Optional system message
            **kwargs: Additional provider-specific parameters
        
        Returns:
            Generated text response
        """
        pass
    
    @abstractmethod
    async def generate_with_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        system_message: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response with tool calling capability.
        
        Args:
            prompt: User prompt
            tools: List of available tools in OpenAI function format
            system_message: Optional system message
            **kwargs: Additional parameters
        
        Returns:
            Dict containing response and any tool calls
        """
        pass

    async def generate_stream(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Optional: stream tokens/deltas from the LLM.

        Providers that don't support streaming can just yield the full text once.
        """
        text = await self.generate(prompt=prompt, system_message=system_message, history=history, **kwargs)
        yield text
    
    def format_messages(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        Format messages for the LLM.
        
        Args:
            prompt: Current user prompt
            system_message: Optional system message
            history: Optional conversation history
        
        Returns:
            Formatted message list
        """
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        if history:
            messages.extend(history)
        
        messages.append({"role": "user", "content": prompt})
        
        return messages

