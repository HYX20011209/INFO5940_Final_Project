"""
Task Manager - Orchestrates multi-agent task execution.
"""

import asyncio
from typing import Dict, Any, List, Optional, Set, Tuple, Callable
from datetime import datetime

from ..agents import PlannerAgent, ResearcherAgent, SynthesizerAgent, CriticAgent
from ..agents.base import Task
from ..llm import OpenAIProvider
from ..tools.registry import tool_registry
from ..tools import WeatherTool, SearchTool
from ..tools.google_maps import GoogleMapsDirectionsTool
from ..tools.rag_search import RAGSearchTool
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
        self.critic = CriticAgent(self.llm_provider) if settings.enable_critic_agent else None
        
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

        # RAG tool (local knowledge base)
        if settings.enable_rag:
            tool_registry.register(RAGSearchTool())
        
        logger.info(f"Registered {len(tool_registry.list_tools())} tools")
    
    async def execute_task(
        self,
        user_request: str,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        stream_reset_callback: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute a complete task from user request to final output.
        
        Args:
            user_request: User's natural language request
        
        Returns:
            Complete execution result
        """
        start_time = datetime.now()
        logger.info(f"Starting task execution: {user_request[:50]}...")

        # Callbacks are per-execution (TaskManager is cached in Streamlit)
        self._event_callback = event_callback
        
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
                research_results,
                stream_callback=stream_callback,
                stream_reset_callback=stream_reset_callback
            )

            critique_result = None
            revisions: List[Dict[str, Any]] = []

            # Phase 4: Critique (optional)
            if self.critic:
                logger.info("Phase 4: Critique")
                critique_result = await self._critic_phase(
                    plan_result=plan_result,
                    final_output=final_result.get("formatted_output", ""),
                    synthesis=final_result.get("synthesis", "")
                )

                # One revision loop if critic requests it
                max_revisions = min(int(settings.max_iterations or 1), 2)
                revision_count = 0
                current_output = final_result.get("formatted_output", "")
                current_synthesis = final_result.get("synthesis", "")
                current_research_results = research_results

                while (
                    critique_result
                    and critique_result.get("success")
                    and critique_result.get("requires_revision")
                    and revision_count < max_revisions
                ):
                    revision_count += 1

                    # Optional: do one extra research pass to fill missing info
                    missing_hint = self._critique_to_missing_info_hint(critique_result)
                    if missing_hint:
                        extra = await self._revision_research(missing_hint)
                        if extra:
                            current_research_results = current_research_results + [extra]

                    revised = await self._synthesis_phase(
                        plan_result,
                        current_research_results,
                        revision_feedback=critique_result,
                        stream_callback=stream_callback,
                        stream_reset_callback=stream_reset_callback
                    )
                    revisions.append({
                        "iteration": revision_count,
                        "critique": critique_result,
                        "revised_output": revised.get("formatted_output", ""),
                        "timestamp": datetime.now().isoformat()
                    })

                    current_output = revised.get("formatted_output", "")
                    current_synthesis = revised.get("synthesis", "")

                    critique_result = await self._critic_phase(
                        plan_result=plan_result,
                        final_output=current_output,
                        synthesis=current_synthesis
                    )

                    # If approved, replace final_result and break
                    if critique_result.get("success") and not critique_result.get("requires_revision"):
                        final_result = revised
                        break

                # If we did revisions but never approved, still return the last revised output
                if revisions and final_result.get("formatted_output") != current_output:
                    final_result["formatted_output"] = current_output
                    final_result["synthesis"] = current_synthesis
                    final_result["sources"] = final_result.get("sources", []) or self._extract_sources_from_research(current_research_results)
            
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
                "critique": critique_result,
                "revisions": revisions,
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
        finally:
            self._event_callback = None
    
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
        subtasks = plan_result.get("subtasks", []) or []
        execution_order = plan_result.get("execution_order", []) or [t.get("id") for t in subtasks if t.get("id")]

        # Build task map
        task_by_id: Dict[str, Dict[str, Any]] = {t["id"]: t for t in subtasks if t.get("id")}
        pending: Set[str] = set(task_by_id.keys())
        completed: Set[str] = set()
        results_by_id: Dict[str, Dict[str, Any]] = {}

        # Concurrency control
        concurrency = max(1, min(5, int(settings.max_iterations or 3)))
        semaphore = asyncio.Semaphore(concurrency)

        async def run_one(task_id: str) -> Tuple[str, Dict[str, Any]]:
            subtask_dict = task_by_id[task_id]
            subtask = Task(
                id=subtask_dict["id"],
                description=subtask_dict.get("description", ""),
                type=subtask_dict.get("type", "general"),
                parameters=subtask_dict.get("parameters", {}),
                depends_on=subtask_dict.get("depends_on", []) or [],
                priority=int(subtask_dict.get("priority", 1) or 1),
                status="in_progress",
            )

            async with semaphore:
                self._log_event("research_start", {"task_id": subtask.id, "description": subtask.description})
                result = await self.researcher.process(subtask)
                self._log_event("research_complete", {
                    "task_id": subtask.id,
                    "success": result.get("success"),
                    "sources": result.get("sources", []),
                })
                return task_id, result

        # Dependency-aware scheduling
        while pending:
            ready = []
            for tid in pending:
                deps = task_by_id[tid].get("depends_on", []) or []
                if all(d in completed for d in deps):
                    ready.append(tid)

            if not ready:
                # Cycle or missing dependency IDs: mark remaining as failed
                for tid in list(pending):
                    results_by_id[tid] = {
                        "success": False,
                        "task_id": tid,
                        "error": "Unresolvable dependencies (cycle or missing task id in depends_on)",
                        "sources": [],
                    }
                break

            # Sort ready by priority (desc) then by execution_order position
            order_index = {tid: i for i, tid in enumerate(execution_order)}
            ready.sort(
                key=lambda tid: (
                    -int(task_by_id[tid].get("priority", 1) or 1),
                    order_index.get(tid, 10**9),
                )
            )

            # Run a batch (bounded by semaphore anyway)
            batch = ready[:concurrency]
            for tid in batch:
                pending.remove(tid)

            finished = await asyncio.gather(*[run_one(tid) for tid in batch])
            for tid, result in finished:
                results_by_id[tid] = result
                completed.add(tid)

        # Return results in execution_order (stable)
        ordered = [results_by_id[tid] for tid in execution_order if tid in results_by_id]
        # Append any results not in execution_order
        for tid, res in results_by_id.items():
            if tid not in execution_order:
                ordered.append(res)
        return ordered
    
    async def _synthesis_phase(
        self,
        plan_result: Dict[str, Any],
        research_results: List[Dict[str, Any]],
        revision_feedback: Optional[Dict[str, Any]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        stream_reset_callback: Optional[Callable[[], None]] = None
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
                "collected_data": research_results,
                "revision_feedback": revision_feedback,
                "stream_callback": stream_callback,
                "stream_reset_callback": stream_reset_callback,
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

    async def _critic_phase(
        self,
        plan_result: Dict[str, Any],
        final_output: str,
        synthesis: str
    ) -> Dict[str, Any]:
        """Run critic agent to evaluate output."""
        if not self.critic:
            return {"success": False, "error": "Critic agent not enabled"}

        critique_task = Task(
            description="Critique the final output",
            type="critique",
            parameters={
                "objective": plan_result.get("objective", ""),
                "plan": plan_result.get("raw_plan", plan_result),
                "output": final_output,
                "synthesis": synthesis,
            },
            status="in_progress",
        )

        self._log_event("critique_start", {"task_id": critique_task.id})
        result = await self.critic.process(critique_task)
        self._log_event("critique_complete", {
            "task_id": critique_task.id,
            "success": result.get("success"),
        })
        return result

    async def _revision_research(self, missing_hint: str) -> Optional[Dict[str, Any]]:
        """Optional extra research to fill missing info suggested by critic."""
        try:
            t = Task(
                description=f"Fill missing information for the plan: {missing_hint}",
                type="research",
                parameters={"hint": missing_hint},
                status="in_progress",
            )
            self._log_event("revision_research_start", {"task_id": t.id})
            r = await self.researcher.process(t)
            self._log_event("revision_research_complete", {"task_id": t.id, "success": r.get("success")})
            return r
        except Exception as e:
            logger.warning(f"Revision research failed: {e}")
            return None

    def _critique_to_missing_info_hint(self, critique_result: Dict[str, Any]) -> str:
        """Extract a short hint from critic output for optional additional research."""
        critique = (critique_result or {}).get("critique") or {}
        critical = critique.get("critical_issues") or []
        weaknesses = critique.get("weaknesses") or []
        suggestions = critique.get("suggestions") or []
        pieces = []
        for arr in (critical, weaknesses, suggestions):
            for x in arr[:2]:
                if isinstance(x, str) and x.strip():
                    pieces.append(x.strip())
        return "; ".join(pieces[:4])

    def _extract_sources_from_research(self, research_results: List[Dict[str, Any]]) -> List[str]:
        sources: Set[str] = set()
        for r in research_results or []:
            for s in r.get("sources", []) or []:
                sources.add(s)
        return sorted(list(sources))
    
    def _log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Log an execution event."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            "data": data
        }
        self.execution_log.append(event)

        cb = getattr(self, "_event_callback", None)
        if cb:
            try:
                cb(event)
            except Exception:
                pass
    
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

