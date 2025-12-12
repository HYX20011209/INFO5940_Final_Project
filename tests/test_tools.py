"""
Unit tests for tools module.
"""

import pytest
from src.tools import WeatherTool, ToolRegistry
from src.tools.base import BaseTool, ToolParameter


class TestWeatherTool:
    """Tests for WeatherTool."""
    
    def test_initialization(self):
        """Test weather tool initialization."""
        tool = WeatherTool()
        assert tool.name == "get_weather"
        assert tool.description is not None
        assert len(tool.parameters) > 0
    
    def test_parameters(self):
        """Test tool parameters definition."""
        tool = WeatherTool()
        params = tool.parameters
        
        assert "location" in params
        assert params["location"].type == "string"
        assert params["location"].required is True
    
    def test_to_openai_format(self):
        """Test conversion to OpenAI format."""
        tool = WeatherTool()
        openai_format = tool.to_openai_format()
        
        assert openai_format["type"] == "function"
        assert "function" in openai_format
        assert openai_format["function"]["name"] == "get_weather"
        assert "parameters" in openai_format["function"]
    
    @pytest.mark.asyncio
    async def test_execute_mock_data(self):
        """Test execution with mock data (no API key)."""
        tool = WeatherTool(api_key=None)
        
        result = await tool.execute(location="Tokyo", units="metric")
        
        assert result.get("success") is True
        assert result.get("location") == "Tokyo"
        assert "temperature" in result
        assert "Mock Data" in result.get("source", "")
    
    def test_validate_parameters(self):
        """Test parameter validation."""
        tool = WeatherTool()
        
        # Valid parameters
        assert tool.validate_parameters(location="Tokyo") is True
        
        # Missing required parameter
        assert tool.validate_parameters(units="metric") is False


class TestToolRegistry:
    """Tests for ToolRegistry."""
    
    def test_initialization(self):
        """Test registry initialization."""
        registry = ToolRegistry()
        assert len(registry.list_tools()) == 0
    
    def test_register_tool(self):
        """Test registering a tool."""
        registry = ToolRegistry()
        tool = WeatherTool()
        
        registry.register(tool)
        
        assert "get_weather" in registry.list_tools()
        assert registry.get_tool("get_weather") is tool
    
    def test_unregister_tool(self):
        """Test unregistering a tool."""
        registry = ToolRegistry()
        tool = WeatherTool()
        
        registry.register(tool)
        registry.unregister("get_weather")
        
        assert "get_weather" not in registry.list_tools()
    
    def test_to_openai_format(self):
        """Test converting all tools to OpenAI format."""
        registry = ToolRegistry()
        tool = WeatherTool()
        registry.register(tool)
        
        openai_tools = registry.to_openai_format()
        
        assert len(openai_tools) == 1
        assert openai_tools[0]["function"]["name"] == "get_weather"
    
    @pytest.mark.asyncio
    async def test_execute_tool(self):
        """Test executing a tool through registry."""
        registry = ToolRegistry()
        tool = WeatherTool(api_key=None)
        registry.register(tool)
        
        result = await registry.execute_tool(
            "get_weather",
            location="London"
        )
        
        assert result.get("success") is True
    
    @pytest.mark.asyncio
    async def test_execute_nonexistent_tool(self):
        """Test executing a non-existent tool."""
        registry = ToolRegistry()
        
        with pytest.raises(ValueError):
            await registry.execute_tool("nonexistent_tool")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

