"""
Tool Registry for managing available tools.
"""

from typing import Dict, List, Any, Optional
from ..utils import get_logger
from .base import BaseTool

logger = get_logger(__name__)


class ToolRegistry:
    """Registry for managing and accessing tools."""
    
    def __init__(self):
        """Initialize the tool registry."""
        self._tools: Dict[str, BaseTool] = {}
        logger.info("Tool registry initialized")
    
    def register(self, tool: BaseTool) -> None:
        """
        Register a new tool.
        
        Args:
            tool: Tool instance to register
        """
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already registered, overwriting")
        
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
    
    def unregister(self, tool_name: str) -> None:
        """
        Unregister a tool.
        
        Args:
            tool_name: Name of tool to unregister
        """
        if tool_name in self._tools:
            del self._tools[tool_name]
            logger.info(f"Unregistered tool: {tool_name}")
    
    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """
        Get a tool by name.
        
        Args:
            tool_name: Name of the tool
        
        Returns:
            Tool instance or None if not found
        """
        return self._tools.get(tool_name)
    
    def list_tools(self) -> List[str]:
        """
        List all registered tool names.
        
        Returns:
            List of tool names
        """
        return list(self._tools.keys())
    
    def get_all_tools(self) -> Dict[str, BaseTool]:
        """
        Get all registered tools.
        
        Returns:
            Dictionary of tool name to tool instance
        """
        return self._tools.copy()
    
    def to_openai_format(self) -> List[Dict[str, Any]]:
        """
        Convert all tools to OpenAI function calling format.
        
        Returns:
            List of tool schemas
        """
        return [tool.to_openai_format() for tool in self._tools.values()]
    
    async def execute_tool(
        self,
        tool_name: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of tool to execute
            **kwargs: Tool parameters
        
        Returns:
            Tool execution result
        
        Raises:
            ValueError: If tool not found or parameters invalid
        """
        tool = self.get_tool(tool_name)
        if not tool:
            raise ValueError(f"Tool '{tool_name}' not found")
        
        if not tool.validate_parameters(**kwargs):
            raise ValueError(f"Invalid parameters for tool '{tool_name}'")
        
        logger.info(f"Executing tool: {tool_name} with params: {kwargs}")
        
        try:
            result = await tool.execute(**kwargs)
            logger.debug(f"Tool '{tool_name}' execution result: {result}")
            return result
        except Exception as e:
            logger.error(f"Tool '{tool_name}' execution failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }


# Global tool registry instance
tool_registry = ToolRegistry()

