"""
Task Manager - Orchestrates multi-agent task execution.
"""

import asyncio
import json
import re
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
        self._event_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self._current_user_request: Optional[str] = None
        self._current_location_scope: Optional[str] = None
        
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
        self._current_user_request = user_request
        self._current_location_scope = self._infer_location_scope_from_request(user_request)
        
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

            # Ensure routes + ticket link research exist when user explicitly asks
            await self._augment_plan_if_needed(user_request, plan_result)
            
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
                # Allow more than 2 revisions; truncation/completeness often needs extra passes.
                max_revisions = min(int(settings.max_iterations or 1), 4)
                revision_count = 0
                current_output = final_result.get("formatted_output", "")
                current_synthesis = final_result.get("synthesis", "")
                current_research_results = research_results or []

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
                "research_results": research_results or [],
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

    async def _augment_plan_if_needed(self, user_request: str, plan_result: Dict[str, Any]) -> None:
        """
        Deterministic augmentation layer:
        - If user explicitly requests routes/commuting/map, ensure we have routing subtasks.
        - If user requests attractions/activities, ensure we have a ticket-link research subtask.
        This avoids relying on the LLM planner to always include these.
        """
        try:
            req = (user_request or "").lower()
            wants_routes = any(k in req for k in ["route", "routes", "commuting", "direction", "directions", "map"])
            wants_attractions = any(k in req for k in ["attraction", "attractions", "theme park", "tickets", "booking"])

            subtasks: List[Dict[str, Any]] = plan_result.get("subtasks", []) or []
            execution_order: List[str] = plan_result.get("execution_order", []) or [t.get("id") for t in subtasks if t.get("id")]

            def _is_valid_route_task(t: Dict[str, Any]) -> bool:
                if (t or {}).get("type") not in ("routing", "directions"):
                    return False
                params = (t or {}).get("parameters") or {}
                if not isinstance(params, dict):
                    return False
                o = params.get("origin")
                d = params.get("destination")
                return isinstance(o, str) and o.strip() and isinstance(d, str) and d.strip()

            invalid_route_ids = [
                (t.get("id") or "")
                for t in subtasks
                if (t.get("type") in ("routing", "directions")) and not _is_valid_route_task(t)
            ]
            if invalid_route_ids:
                invalid_set = set(invalid_route_ids)
                subtasks = [t for t in subtasks if (t.get("id") or "") not in invalid_set]
                execution_order = [tid for tid in execution_order if tid not in invalid_set]
                plan_result["subtasks"] = subtasks
                plan_result["execution_order"] = execution_order
                self._log_event("plan_augmented", {"removed_invalid_routing_tasks": len(invalid_route_ids)})

            routing_count_valid = sum(1 for t in subtasks if _is_valid_route_task(t))
            has_ticket_task = any("ticket" in (t.get("description", "") or "").lower() for t in subtasks)

            if wants_routes and routing_count_valid == 0:
                skeleton = await self._extract_itinerary_skeleton(user_request)
                # Store skeleton for downstream tasks (e.g., tickets)
                plan_params = plan_result.get("parameters") or {}
                if isinstance(plan_params, dict):
                    plan_params["itinerary_skeleton"] = skeleton
                    plan_result["parameters"] = plan_params
                new_tasks = self._build_routing_tasks_from_skeleton(skeleton, existing_ids={t.get("id") for t in subtasks})

                if new_tasks:
                    subtasks.extend(new_tasks)
                    execution_order.extend([t["id"] for t in new_tasks])
                    plan_result["subtasks"] = subtasks
                    plan_result["execution_order"] = execution_order
                    self._log_event("plan_augmented", {"added_routing_tasks": len(new_tasks), "routing_source": "itinerary_skeleton"})

            if wants_attractions and not has_ticket_task:
                # Try to extract attractions from skeleton for deterministic ticket search later
                attractions: List[str] = []
                plan_params = plan_result.get("parameters") or {}
                if isinstance(plan_params, dict):
                    sk = plan_params.get("itinerary_skeleton") or {}
                    for st in (sk.get("stops") or []):
                        for a in (st.get("key_attractions") or [])[:3]:
                            if isinstance(a, str) and a.strip():
                                attractions.append(a.strip())
                # de-dup
                seen = set()
                attractions = [a for a in attractions if not (a in seen or seen.add(a))]

                tid = "tickets_1"
                if tid in {t.get("id") for t in subtasks}:
                    tid = "tickets_auto_1"
                ticket_task = {
                    "id": tid,
                    "description": "Find official ticket/booking links for the top attractions and activities in this trip plan (prefer official sites).",
                    "type": "research",
                    "parameters": {
                        "focus": "tickets_and_booking_links",
                        "location": self._infer_location_scope_from_request(user_request) or "",
                        "attractions": attractions[:8],
                    },
                    "depends_on": [],
                    "priority": 4
                }
                subtasks.append(ticket_task)
                execution_order.append(ticket_task["id"])
                plan_result["subtasks"] = subtasks
                plan_result["execution_order"] = execution_order
                self._log_event("plan_augmented", {"added_ticket_task": True})

        except Exception as e:
            logger.warning(f"Plan augmentation failed: {e}")

    async def _extract_itinerary_skeleton(self, user_request: str) -> Dict[str, Any]:
        """
        Extract a minimal itinerary skeleton for route generation.
        Returns:
          {
            "stops": [{"name":"Orlando, FL","day_start":1,"day_end":3,"key_attractions":["Walt Disney World","Universal Orlando Resort"]}, ...]
          }
        """
        prompt = f"""Extract an itinerary skeleton (stops) from the following travel request.

Request:
{user_request}

Return ONLY strict JSON:
{{
  "stops": [
    {{
      "name": "City, State (or City, Country)",
      "day_start": 1,
      "day_end": 3,
      "key_attractions": ["Attraction 1", "Attraction 2"]
    }}
  ]
}}

Rules:
- Each stop name must be a specific city/area (NOT just a state like 'Florida' and NOT a country like 'USA').
- If the user doesn't specify exact day allocations, propose a reasonable split across 2-4 stops.
- key_attractions: 0-3 per stop (only major ones).
"""
        raw = await self.llm_provider.generate(prompt=prompt, system_message="Return strict JSON only.")
        txt = raw.strip()
        if "```" in txt:
            # take the last fenced chunk contents
            txt = txt.split("```")[-2] if len(txt.split("```")) >= 3 else txt.replace("```json", "").replace("```", "")
        try:
            data = json.loads(txt)
        except Exception:
            data = {}
        return data or {}

    def _infer_location_scope_from_request(self, user_request: str) -> Optional[str]:
        """
        Best-effort location scope extraction used to keep searches/routes on-topic.
        Keep it conservative to avoid injecting wrong locations.
        """
        req = (user_request or "").strip()
        low = req.lower()
        if "florida" in low:
            return "Florida"
        if "new york" in low or "nyc" in low:
            return "New York"
        if "boston" in low:
            return "Boston"
        m = re.search(r"\bto\s+([A-Z][A-Za-z .,'-]{2,60})", req)
        if m:
            cand = m.group(1).strip()
            cand = re.split(r"[\n\r.;:()]", cand)[0].strip()
            if cand:
                return cand
        return None

    def _parse_route_endpoints(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse 'A -> B' or 'A → B' patterns from a string."""
        if not text:
            return None, None
        s = str(text).strip()
        m = re.search(r"(.+?)\s*(?:->|→)\s*(.+)", s)
        if not m:
            return None, None
        a = (m.group(1) or "").strip()
        b = (m.group(2) or "").strip()
        a = re.split(r"[\n\r;]", a)[0].strip()
        b = re.split(r"[\n\r;]", b)[0].strip()
        return (a or None), (b or None)

    def _is_bad_place(self, name: str) -> bool:
        if not name:
            return True
        s = name.strip()
        low = s.lower()
        # Too generic / meaningless destinations
        bad_exact = {"florida", "usa", "united states", "us", "u.s.", "america"}
        if low in bad_exact:
            return True
        # Single-word locations tend to be too generic here
        if " " not in s and "," not in s and len(s) <= 12:
            # allow e.g. "Miami" but still treat as weak; we will keep only if paired with context later
            return False
        # Reject patterns like "Florida, USA"
        if re.fullmatch(r"\s*florida\s*,\s*(usa|united states)\s*", low):
            return True
        return False

    def _normalize_place(self, place: str, context_city: Optional[str] = None) -> str:
        """If place is an attraction without city context, append stop city context."""
        p = (place or "").strip()
        if not p:
            return p
        if context_city and ("," not in p) and (context_city.lower() not in p.lower()):
            return f"{p}, {context_city}"
        return p

    def _build_routing_tasks_from_skeleton(self, skeleton: Dict[str, Any], existing_ids: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
        existing_ids = existing_ids or set()
        stops = (skeleton or {}).get("stops") or []
        # Filter out bad stops
        cleaned = []
        for st in stops:
            name = (st or {}).get("name") or ""
            if self._is_bad_place(name):
                continue
            cleaned.append(st)

        if len(cleaned) < 1:
            return []

        tasks: List[Dict[str, Any]] = []
        def make_id(base: str) -> str:
            tid = base
            i = 2
            while tid in existing_ids or any(t["id"] == tid for t in tasks):
                tid = f"{base}_{i}"
                i += 1
            return tid

        # Create inter-stop transfer routes (stop_i -> stop_{i+1})
        for i in range(len(cleaned) - 1):
            a = cleaned[i]
            b = cleaned[i + 1]
            origin = (a.get("name") or "").strip()
            destination = (b.get("name") or "").strip()
            if self._is_bad_place(origin) or self._is_bad_place(destination):
                continue
            day_start = a.get("day_start")
            day_end = b.get("day_start") or b.get("day_end")
            label = f"Transfer: {origin} → {destination}"
            tid = make_id(f"route_transfer_{i+1}")
            tasks.append({
                "id": tid,
                "description": f"Get directions (transfer): {origin} -> {destination}",
                "type": "routing",
                "parameters": {
                    "origin": origin,
                    "destination": destination,
                    "mode": "driving",
                    "language": "en",
                    "alternatives": False,
                    "route_label": label,
                    "day_range": f"Days {day_start}-{day_end}" if day_start and day_end else None,
                },
                "depends_on": [],
                "priority": 6
            })

        # Create attraction commute routes per stop (stop -> attraction)
        for idx, st in enumerate(cleaned):
            city = (st.get("name") or "").strip()
            day_start = st.get("day_start")
            day_end = st.get("day_end")
            for j, attr in enumerate((st.get("key_attractions") or [])[:2], 1):
                destination = self._normalize_place(str(attr), context_city=city)
                if self._is_bad_place(city) or self._is_bad_place(destination):
                    continue
                label = f"Commute: {city} → {attr}"
                tid = make_id(f"route_commute_{idx+1}_{j}")
                tasks.append({
                    "id": tid,
                    "description": f"Get directions (commute): {city} -> {destination}",
                    "type": "routing",
                    "parameters": {
                        "origin": city,
                        "destination": destination,
                        "mode": "driving",
                        "language": "en",
                        "alternatives": False,
                        "route_label": label,
                        "day_range": f"Days {day_start}-{day_end}" if day_start and day_end else None,
                    },
                    "depends_on": [],
                    "priority": 5
                })

        # Cap total routes
        return tasks[:10]
    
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
            # Inject a location scope hint to keep downstream web_search on topic
            if self._current_location_scope and isinstance(subtask_dict.get("parameters"), dict):
                if not subtask_dict["parameters"].get("location_scope"):
                    subtask_dict["parameters"]["location_scope"] = self._current_location_scope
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
                # Guardrail: skip synthesis-like subtasks during research phase (handled later)
                if subtask.type == "synthesis" or (
                    isinstance(subtask.description, str)
                    and "synthesiz" in subtask.description.lower()
                    and subtask.type in ("research", "general")
                ):
                    result = {
                        "success": True,
                        "task_id": subtask.id,
                        "findings": [],
                        "tool_calls": [],
                        "summary": "Skipped synthesis-like subtask during research phase (handled later).",
                        "sources": [],
                        "skipped": True,
                    }
                # Deterministic ticket search to avoid query drift
                elif isinstance(subtask.parameters, dict) and subtask.parameters.get("focus") == "tickets_and_booking_links":
                    result = await self._execute_ticket_search(subtask)
                # For routing tasks, call get_directions directly (guarantees Google Maps usage)
                elif subtask.type in ("routing", "directions"):
                    params = subtask.parameters or {}
                    origin = params.get("origin")
                    destination = params.get("destination")
                    # Defensive: never call Google Maps with empty endpoints
                    if not (isinstance(origin, str) and origin.strip() and isinstance(destination, str) and destination.strip()):
                        # Try to parse from route_label or description (e.g., "Transfer: A → B")
                        a, b = self._parse_route_endpoints(params.get("route_label") or "")
                        if not (a and b):
                            a, b = self._parse_route_endpoints(subtask.description or "")
                        if a and b:
                            origin, destination = a, b
                    if not (isinstance(origin, str) and origin.strip() and isinstance(destination, str) and destination.strip()):
                        result = {
                            "success": False,
                            "task_id": subtask.id,
                            "error": "Routing task missing valid origin/destination; skipped get_directions to avoid Google Maps 400.",
                            "tool_calls": [],
                            "sources": [],
                        }
                        self._log_event("research_complete", {
                            "task_id": subtask.id,
                            "success": result.get("success"),
                            "sources": result.get("sources", []),
                        })
                        return task_id, result

                    origin = origin.strip()
                    destination = destination.strip()
                    mode = params.get("mode", "driving")
                    language = params.get("language", "en")
                    alternatives = bool(params.get("alternatives", False))
                    route_label = params.get("route_label")
                    day_range = params.get("day_range")

                    tool_result = await tool_registry.execute_tool(
                        "get_directions",
                        origin=origin,
                        destination=destination,
                        mode=mode,
                        language=language,
                        alternatives=alternatives,
                    )

                    if tool_result.get("success"):
                        summary = (
                            f"Route {tool_result.get('origin')} -> {tool_result.get('destination')}: "
                            f"{tool_result.get('distance')} / {tool_result.get('duration')}"
                        )
                        result = {
                            "success": True,
                            "task_id": subtask.id,
                            "findings": [{"source": "get_directions", "data": tool_result}],
                            "tool_calls": [{
                                "tool": "get_directions",
                                "arguments": {
                                    "origin": origin,
                                    "destination": destination,
                                    "mode": mode,
                                    "language": language,
                                    "alternatives": alternatives,
                                    "route_label": route_label,
                                    "day_range": day_range,
                                },
                                "result": tool_result,
                            }],
                            "summary": summary,
                            "sources": ["get_directions"],
                        }
                    else:
                        result = {
                            "success": False,
                            "task_id": subtask.id,
                            "error": tool_result.get("error", "get_directions failed"),
                            "tool_calls": [{
                                "tool": "get_directions",
                                "arguments": {
                                    "origin": origin,
                                    "destination": destination,
                                    "mode": mode,
                                    "language": language,
                                    "alternatives": alternatives,
                                    "route_label": route_label,
                                    "day_range": day_range,
                                },
                                "result": tool_result,
                            }],
                            "sources": [],
                        }
                else:
                    result = await self.researcher.process(subtask)
                self._log_event("research_complete", {
                    "task_id": subtask.id,
                    "success": result.get("success"),
                    "sources": result.get("sources", []),
                })
                # Reflect status back into plan for reporting
                subtask_dict["status"] = "completed" if result.get("success") else "failed"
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

    async def _execute_ticket_search(self, task: Task) -> Dict[str, Any]:
        """
        Deterministic ticket/booking link search:
        - Builds focused queries from provided attractions + location
        - Executes web_search directly to prevent unrelated queries (e.g., Eiffel Tower)
        """
        params = task.parameters or {}
        location = params.get("location", "")
        attractions = params.get("attractions", []) or []
        if not attractions:
            # fallback generic query
            attractions = ["Disney World", "Universal Orlando", "Everglades airboat tour"]

        tool_calls = []
        findings = []
        results_flat = []
        for a in attractions[:8]:
            q = f"{a} official tickets booking site {location}".strip()
            r = await tool_registry.execute_tool("web_search", query=q, num_results=5)
            tool_calls.append({"tool": "web_search", "arguments": {"query": q, "num_results": 5}, "result": r})
            if r.get("success"):
                findings.append({"source": "web_search", "data": r})
                for it in (r.get("results") or [])[:3]:
                    url = it.get("url")
                    title = it.get("title")
                    if url:
                        results_flat.append({"attraction": a, "title": title, "url": url})

        # Build summary emphasizing direct URLs
        lines = ["Official/booking links (best-effort):"]
        for item in results_flat[:15]:
            lines.append(f"- {item['attraction']}: {item.get('title','')} — {item['url']}")

        return {
            "success": True,
            "task_id": task.id,
            "findings": findings,
            "tool_calls": tool_calls,
            "summary": "\n".join(lines),
            "sources": ["web_search"],
        }
    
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
                description=f"Fill missing information for this request: {self._current_user_request or ''}\nMissing: {missing_hint}\nStay strictly on the same destination/location scope.",
                type="research",
                parameters={
                    "hint": missing_hint,
                    "location_scope": self._current_location_scope or "",
                },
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

