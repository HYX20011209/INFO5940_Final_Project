"""
Base Tool interface for external tool integration.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class ToolParameter(BaseModel):
    """Definition of a tool parameter."""
    type: str = Field(..., description="Parameter type (string, number, boolean, etc.)")
    description: str = Field(..., description="Parameter description")
    required: bool = Field(default=True, description="Whether parameter is required")
    enum: Optional[list] = Field(default=None, description="Allowed values (optional)")


class BaseTool(ABC):
    """Abstract base class for external tools."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name (must be unique)."""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description for LLM understanding."""
        pass
    
    @property
    @abstractmethod
    def parameters(self) -> Dict[str, ToolParameter]:
        """Tool parameters definition."""
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute the tool with given parameters.
        
        Args:
            **kwargs: Tool-specific parameters
        
        Returns:
            Execution result as a dictionary
        """
        pass
    
    def to_openai_format(self) -> Dict[str, Any]:
        """
        Convert tool definition to OpenAI function calling format.
        
        Returns:
            OpenAI function schema
        """
        properties = {}
        required = []
        
        for param_name, param_def in self.parameters.items():
            properties[param_name] = {
                "type": param_def.type,
                "description": param_def.description
            }
            if param_def.enum:
                properties[param_name]["enum"] = param_def.enum
            
            if param_def.required:
                required.append(param_name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }
    
    def validate_parameters(self, **kwargs) -> bool:
        """
        Validate input parameters.
        
        Args:
            **kwargs: Parameters to validate
        
        Returns:
            True if valid, False otherwise
        """
        for param_name, param_def in self.parameters.items():
            if param_def.required and param_name not in kwargs:
                return False
        return True

