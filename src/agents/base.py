"""
Base Agent class and message structures.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Any, Optional
from uuid import uuid4

from ..llm import BaseLLMProvider
from ..utils import get_logger

logger = get_logger(__name__)


class AgentRole(Enum):
    """Enumeration of agent roles."""
    PLANNER = "planner"
    RESEARCHER = "researcher"
    SYNTHESIZER = "synthesizer"
    CRITIC = "critic"
    ORCHESTRATOR = "orchestrator"


@dataclass
class AgentMessage:
    """Message structure for inter-agent communication."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    from_agent: str = ""
    to_agent: str = ""
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary."""
        return {
            "id": self.id,
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class Task:
    """Task structure for agent execution."""
    
    id: str = field(default_factory=lambda: str(uuid4()))
    description: str = ""
    type: str = "general"
    parameters: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    priority: int = 1
    status: str = "pending"  # pending, in_progress, completed, failed
    result: Optional[Dict[str, Any]] = None
    assigned_to: Optional[str] = None
    parent_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert task to dictionary."""
        return {
            "id": self.id,
            "description": self.description,
            "type": self.type,
            "parameters": self.parameters,
            "depends_on": self.depends_on,
            "priority": self.priority,
            "status": self.status,
            "result": self.result,
            "assigned_to": self.assigned_to,
            "parent_id": self.parent_id,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    def __init__(
        self,
        name: str,
        role: AgentRole,
        llm_provider: BaseLLMProvider,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize the agent.
        
        Args:
            name: Agent name
            role: Agent role
            llm_provider: LLM provider instance
            system_prompt: Custom system prompt (optional)
        """
        self.name = name
        self.role = role
        self.llm_provider = llm_provider
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.conversation_history: List[Dict[str, str]] = []
        
        logger.info(f"Initialized agent: {self.name} ({self.role.value})")
    
    @abstractmethod
    def _default_system_prompt(self) -> str:
        """
        Get the default system prompt for this agent.
        
        Returns:
            System prompt string
        """
        pass
    
    @abstractmethod
    async def process(self, task: Task) -> Dict[str, Any]:
        """
        Process a task and return the result.
        
        Args:
            task: Task to process
        
        Returns:
            Processing result
        """
        pass
    
    async def generate_response(
        self,
        prompt: str,
        use_history: bool = True
    ) -> str:
        """
        Generate a response using the LLM.
        
        Args:
            prompt: User prompt
            use_history: Whether to include conversation history
        
        Returns:
            Generated response
        """
        history = self.conversation_history if use_history else None
        
        response = await self.llm_provider.generate(
            prompt=prompt,
            system_message=self.system_prompt,
            history=history
        )
        
        # Update conversation history
        if use_history:
            self.conversation_history.append({"role": "user", "content": prompt})
            self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
        logger.debug(f"Cleared conversation history for {self.name}")
    
    def create_message(
        self,
        to_agent: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> AgentMessage:
        """
        Create a message to another agent.
        
        Args:
            to_agent: Target agent name
            content: Message content
            metadata: Optional metadata
        
        Returns:
            AgentMessage instance
        """
        return AgentMessage(
            from_agent=self.name,
            to_agent=to_agent,
            content=content,
            metadata=metadata or {}
        )
    
    def log_task_start(self, task: Task) -> None:
        """Log the start of task processing."""
        logger.info(f"[{self.name}] Starting task: {task.description[:50]}...")
    
    def log_task_complete(self, task: Task) -> None:
        """Log the completion of task processing."""
        logger.info(f"[{self.name}] Completed task: {task.id}")

