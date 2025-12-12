"""
Unit tests for agent modules.
"""

import pytest
import asyncio
from src.agents import PlannerAgent, ResearcherAgent, SynthesizerAgent
from src.agents.base import Task, AgentRole
from src.llm import OpenAIProvider
from src.tools.registry import ToolRegistry
from src.utils import settings


@pytest.fixture
def llm_provider():
    """Create a mock LLM provider for testing."""
    # In real tests, use a mock to avoid API calls
    return OpenAIProvider()


@pytest.fixture
def tool_registry():
    """Create a tool registry for testing."""
    return ToolRegistry()


class TestPlannerAgent:
    """Tests for PlannerAgent."""
    
    def test_initialization(self, llm_provider):
        """Test planner agent initialization."""
        planner = PlannerAgent(llm_provider)
        assert planner.name == "Planner"
        assert planner.role == AgentRole.PLANNER
        assert planner.llm_provider is not None
    
    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not settings.openai_api_key or settings.openai_api_key == "sk-your-key-here",
        reason="OpenAI API key not configured"
    )
    async def test_process_simple_task(self, llm_provider):
        """Test processing a simple planning task."""
        planner = PlannerAgent(llm_provider)
        
        task = Task(
            description="Plan a simple day trip to the beach",
            type="planning"
        )
        
        result = await planner.process(task)
        
        assert result.get("success") is True
        assert "subtasks" in result
        assert len(result["subtasks"]) > 0


class TestResearcherAgent:
    """Tests for ResearcherAgent."""
    
    def test_initialization(self, llm_provider, tool_registry):
        """Test researcher agent initialization."""
        researcher = ResearcherAgent(llm_provider, tool_registry)
        assert researcher.name == "Researcher"
        assert researcher.role == AgentRole.RESEARCHER
        assert researcher.tool_registry is not None


class TestSynthesizerAgent:
    """Tests for SynthesizerAgent."""
    
    def test_initialization(self, llm_provider):
        """Test synthesizer agent initialization."""
        synthesizer = SynthesizerAgent(llm_provider)
        assert synthesizer.name == "Synthesizer"
        assert synthesizer.role == AgentRole.SYNTHESIZER
    
    @pytest.mark.asyncio
    async def test_format_output(self, llm_provider):
        """Test output formatting."""
        synthesizer = SynthesizerAgent(llm_provider)
        
        synthesis = "This is a test synthesis."
        sources = ["Source 1", "Source 2"]
        
        formatted = synthesizer._format_output(synthesis, sources)
        
        assert synthesis in formatted
        assert "Sources" in formatted or "sources" in formatted.lower()


class TestTask:
    """Tests for Task dataclass."""
    
    def test_task_creation(self):
        """Test creating a task."""
        task = Task(
            description="Test task",
            type="test"
        )
        
        assert task.description == "Test task"
        assert task.type == "test"
        assert task.status == "pending"
        assert task.id is not None
    
    def test_task_to_dict(self):
        """Test converting task to dictionary."""
        task = Task(description="Test", type="test")
        task_dict = task.to_dict()
        
        assert isinstance(task_dict, dict)
        assert task_dict["description"] == "Test"
        assert task_dict["type"] == "test"
        assert "id" in task_dict


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

