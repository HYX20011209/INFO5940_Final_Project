"""
Task Manager - Orchestrates multi-agent task execution.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime

from ..agents import PlannerAgent, ResearcherAgent, SynthesizerAgent
from ..agents.base import Task
from ..llm import OpenAIProvider
from ..tools.registry import tool_registry
from ..tools import WeatherTool, SearchTool
from ..tools.google_maps import GoogleMapsDirectionsTool
from ..utils import get_logger, settings

logger = get_logger(__name__)


class TaskManager:
    """Manages the execution of tasks across multiple agents."""
    
    def __init__(
        self,
        llm_provider: Optional[OpenAIProvider] = None,
        enable_tools: bool = True
    ):
        """
        Initialize the task manager.
        
        Args:
            llm_provider: LLM provider instance
            enable_tools: Whether to enable external tools
        """
        # Initialize LLM provider
        self.llm_provider = llm_provider or OpenAIProvider()
        
        # Initialize agents
        self.planner = PlannerAgent(self.llm_provider)
        self.researcher = ResearcherAgent(self.llm_provider, tool_registry)
        self.synthesizer = SynthesizerAgent(self.llm_provider)
        
        # Register tools
        if enable_tools:
            self._register_tools()
        
        # Execution tracking
        self.execution_log: List[Dict[str, Any]] = []
        
        logger.info("Task Manager initialized")
    
    def _register_tools(self) -> None:
        """Register available tools."""
        # Weather tool
        tool_registry.register(WeatherTool())

        # Web search tool (SerpAPI)
        tool_registry.register(SearchTool())

        # Google Maps directions tool
        tool_registry.register(GoogleMapsDirectionsTool())
        
        logger.info(f"Registered {len(tool_registry.list_tools())} tools")
    
    async def execute_task(self, user_request: str) -> Dict[str, Any]:
        """
        Execute a complete task from user request to final output.
        
        Args:
            user_request: User's natural language request
        
        Returns:
            Complete execution result
        """
        start_time = datetime.now()
        logger.info(f"Starting task execution: {user_request[:50]}...")
        
        try:
            # Phase 1: Planning
            logger.info("Phase 1: Planning")
            plan_result = await self._planning_phase(user_request)
            
            if not plan_result.get("success"):
                return {
                    "success": False,
                    "error": "Planning phase failed",
                    "details": plan_result
                }
            
            # Phase 2: Research
            logger.info("Phase 2: Research")
            research_results = await self._research_phase(plan_result)
            
            # Phase 3: Synthesis
            logger.info("Phase 3: Synthesis")
            final_result = await self._synthesis_phase(
                plan_result,
                research_results
            )
            
            # Calculate execution time
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Compile final output
            output = {
                "success": True,
                "user_request": user_request,
                "plan": plan_result,
                "research_results": research_results,
                "final_output": final_result.get("formatted_output", ""),
                "synthesis": final_result.get("synthesis", ""),
                "sources": final_result.get("sources", []),
                "execution_time_seconds": execution_time,
                "execution_log": self.execution_log,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Task execution completed in {execution_time:.2f}s")
            return output
        
        except Exception as e:
            logger.error(f"Task execution failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
                "execution_log": self.execution_log
            }
    
    async def _planning_phase(self, user_request: str) -> Dict[str, Any]:
        """
        Execute the planning phase.
        
        Args:
            user_request: User request
        
        Returns:
            Planning result
        """
        # Create planning task
        planning_task = Task(
            description=user_request,
            type="planning",
            status="in_progress"
        )
        
        # Log
        self._log_event("planning_start", {"task_id": planning_task.id})
        
        # Execute planning
        result = await self.planner.process(planning_task)
        
        # Log
        self._log_event("planning_complete", {
            "task_id": planning_task.id,
            "success": result.get("success"),
            "subtasks_count": len(result.get("subtasks", []))
        })
        
        return result
    
    async def _research_phase(
        self,
        plan_result: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Execute the research phase.
        
        Args:
            plan_result: Planning result
        
        Returns:
            List of research results
        """
        subtasks = plan_result.get("subtasks", [])
        results = []
        
        for subtask_dict in subtasks:
            # Convert dict back to Task
            subtask = Task(
                id=subtask_dict["id"],
                description=subtask_dict["description"],
                type=subtask_dict["type"],
                parameters=subtask_dict.get("parameters", {}),
                status="in_progress"
            )
            
            # Log
            self._log_event("research_start", {
                "task_id": subtask.id,
                "description": subtask.description
            })
            
            # Execute research
            result = await self.researcher.process(subtask)
            results.append(result)
            
            # Log
            self._log_event("research_complete", {
                "task_id": subtask.id,
                "success": result.get("success"),
                "sources": result.get("sources", [])
            })
        
        return results
    
    async def _synthesis_phase(
        self,
        plan_result: Dict[str, Any],
        research_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Execute the synthesis phase.
        
        Args:
            plan_result: Planning result
            research_results: Research results
        
        Returns:
            Synthesis result
        """
        # Create synthesis task
        synthesis_task = Task(
            description="Synthesize research results into final output",
            type="synthesis",
            parameters={
                "objective": plan_result.get("objective", ""),
                "collected_data": research_results
            },
            status="in_progress"
        )
        
        # Log
        self._log_event("synthesis_start", {"task_id": synthesis_task.id})
        
        # Execute synthesis
        result = await self.synthesizer.process(synthesis_task)
        
        # Log
        self._log_event("synthesis_complete", {
            "task_id": synthesis_task.id,
            "success": result.get("success")
        })
        
        return result
    
    def _log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Log an execution event."""
        self.execution_log.append({
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            "data": data
        })
    
    def get_execution_summary(self) -> str:
        """
        Get a human-readable execution summary.
        
        Returns:
            Summary text
        """
        if not self.execution_log:
            return "No execution log available."
        
        summary_lines = ["# Execution Summary\n"]
        
        for event in self.execution_log:
            timestamp = event["timestamp"]
            event_type = event["event"]
            data = event["data"]
            
            summary_lines.append(f"**{timestamp}** - {event_type}")
            
            if event_type == "planning_complete":
                summary_lines.append(f"  - Subtasks created: {data.get('subtasks_count', 0)}")
            elif event_type == "research_complete":
                summary_lines.append(f"  - Sources: {', '.join(data.get('sources', []))}")
        
        return "\n".join(summary_lines)

