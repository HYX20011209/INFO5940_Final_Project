"""
Synthesizer Agent - Responsible for integrating results and generating final output.
"""

import json
import re
from typing import Dict, Any, List, Optional, Callable, Tuple
from datetime import datetime

from .base import BaseAgent, AgentRole, Task
from ..llm import BaseLLMProvider
from ..utils import get_logger, settings

logger = get_logger(__name__)


class SynthesizerAgent(BaseAgent):
    """Agent responsible for synthesizing results into final output."""
    
    def __init__(self, llm_provider: BaseLLMProvider, name: str = "Synthesizer"):
        """
        Initialize the Synthesizer agent.
        
        Args:
            llm_provider: LLM provider instance
            name: Agent name
        """
        super().__init__(
            name=name,
            role=AgentRole.SYNTHESIZER,
            llm_provider=llm_provider
        )
    
    def _default_system_prompt(self) -> str:
        return """You are an expert synthesis agent. Your role is to:
1. Integrate information from multiple sources
2. Create coherent, well-structured outputs
3. Format results in user-friendly ways (tables, lists, etc.)
4. Ensure all sources are properly cited
5. Highlight key insights and actionable items

When synthesizing results, you should:
- Organize information logically
- Remove redundancies
- Highlight important points
- Provide clear structure (sections, bullet points, tables)
- Include source citations
- Make the output actionable and easy to understand"""
    
    async def process(self, task: Task) -> Dict[str, Any]:
        """
        Process a synthesis task.
        
        Args:
            task: Synthesis task with collected data
        
        Returns:
            Synthesized output
        """
        self.log_task_start(task)
        
        try:
            # Extract collected data
            collected_data = task.parameters.get("collected_data", [])
            original_objective = task.parameters.get("objective", task.description)
            revision_feedback = task.parameters.get("revision_feedback")
            stream_callback = task.parameters.get("stream_callback")
            stream_reset_callback = task.parameters.get("stream_reset_callback")
            
            # Generate synthesized output
            result = await self._synthesize_output(
                objective=original_objective,
                data=collected_data,
                revision_feedback=revision_feedback,
                stream_callback=stream_callback,
                stream_reset_callback=stream_reset_callback
            )
            
            self.log_task_complete(task)
            return result
        
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _synthesize_output(
        self,
        objective: str,
        data: List[Dict[str, Any]],
        revision_feedback: Any = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        stream_reset_callback: Optional[Callable[[], None]] = None
    ) -> Dict[str, Any]:
        """
        Synthesize collected data into final output.
        
        Args:
            objective: Original objective
            data: Collected research data
        
        Returns:
            Synthesized result
        """
        # Build synthesis prompt
        prompt = self._build_synthesis_prompt(objective, data, revision_feedback=revision_feedback)

        max_tokens = int(getattr(settings, "openai_max_tokens", 8000) or 8000)
        
        # Generate synthesis (stream if callback provided)
        if stream_callback:
            if stream_reset_callback:
                try:
                    stream_reset_callback()
                except Exception:
                    pass

            chunks: List[str] = []
            async for delta in self.llm_provider.generate_stream(
                prompt=prompt,
                system_message=self.system_prompt,
                max_tokens=max_tokens,
            ):
                chunks.append(delta)
                try:
                    stream_callback(delta)
                except Exception:
                    pass
            synthesis = "".join(chunks)
        else:
            synthesis = await self.llm_provider.generate(
                prompt=prompt,
                system_message=self.system_prompt,
                max_tokens=max_tokens,
            )

        # If output appears truncated/incomplete (common for multi-day itineraries), auto-continue.
        synthesis = await self._auto_continue_if_needed(
            objective=objective,
            synthesis=synthesis,
            stream_callback=stream_callback,
            max_tokens=max_tokens,
        )
        
        # Extract sources
        sources = self._extract_sources(data)
        
        # Format output
        formatted_output = self._format_output(synthesis, sources)
        
        return {
            "success": True,
            "objective": objective,
            "synthesis": synthesis,
            "formatted_output": formatted_output,
            "sources": sources,
            "timestamp": datetime.now().isoformat()
        }

    def _infer_trip_days(self, objective: str) -> Optional[int]:
        m = re.search(r"(\d+)\s*-\s*day|\b(\d+)\s*day", (objective or "").lower())
        if not m:
            return None
        for g in m.groups():
            if g and g.isdigit():
                try:
                    return int(g)
                except Exception:
                    return None
        return None

    def _looks_truncated(self, text: str) -> bool:
        if not text:
            return False
        t = text.strip()
        # Common truncation artifacts observed in your runs
        if t.endswith("If you") or t.endswith("If you...") or t.endswith("https://www") or t.endswith("https://"):
            return True
        # dangling markdown link
        if re.search(r"\[([^\]]+)\]\(https?://[^\)]*$", t):
            return True
        return False

    def _missing_last_day(self, text: str, days: int) -> bool:
        if not text or not days:
            return False
        # Look for Day N header
        pat = re.compile(rf"\bday\s*{days}\b", re.IGNORECASE)
        return pat.search(text) is None

    async def _auto_continue_if_needed(
        self,
        objective: str,
        synthesis: str,
        stream_callback: Optional[Callable[[str], None]],
        max_tokens: int,
    ) -> str:
        days = self._infer_trip_days(objective) or 0
        need = False
        if days >= 4 and self._missing_last_day(synthesis, days):
            need = True
        if self._looks_truncated(synthesis):
            need = True
        if not need:
            return synthesis

        # Continue up to 2 times to avoid infinite loops.
        out = synthesis
        for _ in range(2):
            days = self._infer_trip_days(objective) or days
            if days and not self._missing_last_day(out, days) and not self._looks_truncated(out):
                break

            tail = out[-1500:]
            cont_prompt = f"""Continue the answer EXACTLY where it left off.

Objective:
{objective}

Last part of your previous output (for continuity):
{tail}

Rules:
- Do NOT repeat content already written.
- Finish all remaining itinerary days up to Day {days if days else 'N'} (if applicable).
- Do NOT leave placeholders or unfinished sentences.
- Keep the same markdown style and include booking links inline where relevant.
"""
            if stream_callback:
                chunks: List[str] = []
                async for delta in self.llm_provider.generate_stream(
                    prompt=cont_prompt,
                    system_message=self.system_prompt,
                    max_tokens=max_tokens,
                ):
                    chunks.append(delta)
                    try:
                        stream_callback(delta)
                    except Exception:
                        pass
                more = "".join(chunks)
            else:
                more = await self.llm_provider.generate(
                    prompt=cont_prompt,
                    system_message=self.system_prompt,
                    max_tokens=max_tokens,
                )
            if not more.strip():
                break
            out = (out.rstrip() + "\n" + more.lstrip())

        return out
    
    def _build_synthesis_prompt(
        self,
        objective: str,
        data: List[Dict[str, Any]],
        revision_feedback: Any = None
    ) -> str:
        """Build the synthesis prompt."""
        # Format the collected data
        data_text = self._format_data_for_prompt(data)

        revision_text = ""
        if revision_feedback:
            try:
                revision_text = "\n\nREVISION FEEDBACK (from Critic):\n" + json.dumps(revision_feedback, indent=2)
            except Exception:
                revision_text = f"\n\nREVISION FEEDBACK (from Critic):\n{revision_feedback}"
        
        prompt = f"""Please synthesize the following information into a comprehensive, well-structured response:

OBJECTIVE:
{objective}

COLLECTED DATA:
{data_text}
{revision_text}

Create a complete, actionable response that:
1. Directly addresses the objective
2. Integrates all relevant information
3. Is well-organized and easy to read
4. Includes specific details (dates, numbers, names, addresses, prices) when available
5. Cites sources appropriately

If this is a travel itinerary:
- For each attraction/activity that likely requires advance booking, include a booking URL INLINE in the relevant section
  (prefer official sites). Use markdown links like: (Tickets: [Official site](https://...)).
- Do not move all ticket links into a separate section; keep them next to the related attraction/activity.

Important quality constraints:
- Avoid placeholders like "[Provide estimated cost]". If exact numbers are unavailable, provide reasonable ranges and clearly state assumptions.
- Prefer tool/RAG-derived facts over generic statements.
- If information is uncertain, label it as an estimate and suggest how to verify.

Format your response with clear sections and use markdown formatting (headers, bullet points, tables) where appropriate."""
        
        return prompt
    
    def _format_data_for_prompt(self, data: List[Dict[str, Any]]) -> str:
        """Format collected data for the prompt."""
        if not data:
            return "No data collected."
        
        formatted = []
        for i, item in enumerate(data, 1):
            task_id = item.get("task_id", f"task_{i}")
            summary = item.get("summary", "No summary available")
            sources = item.get("sources", [])
            
            formatted.append(f"""
--- Data Source {i} (Task: {task_id}) ---
Summary: {summary}
Sources: {', '.join(sources)}
""")
        
        return "\n".join(formatted)
    
    def _extract_sources(self, data: List[Dict[str, Any]]) -> List[str]:
        """Extract all unique sources from the data."""
        sources = set()
        for item in data:
            item_sources = item.get("sources", [])
            sources.update(item_sources)
        return sorted(list(sources))
    
    def _format_output(self, synthesis: str, sources: List[str]) -> str:
        """
        Format the final output with sources.
        
        Args:
            synthesis: Synthesized text
            sources: List of sources
        
        Returns:
            Formatted output string
        """
        output = synthesis
        
        # Add sources section if not already present
        if sources and "## Sources" not in output and "## References" not in output:
            output += "\n\n---\n\n## 📚 Sources\n\n"
            for source in sources:
                output += f"- {source}\n"
        
        return output
    
    async def create_summary(
        self,
        objective: str,
        plan: Dict[str, Any],
        results: List[Dict[str, Any]]
    ) -> str:
        """
        Create a high-level summary of the entire task execution.
        
        Args:
            objective: Original objective
            plan: Execution plan
            results: All task results
        
        Returns:
            Summary text
        """
        prompt = f"""Create a concise executive summary of the following task execution:

OBJECTIVE: {objective}

PLAN: {json.dumps(plan, indent=2)}

RESULTS: {json.dumps(results, indent=2)}

Provide a 2-3 paragraph summary highlighting:
1. What was accomplished
2. Key findings
3. Any limitations or caveats"""
        
        summary = await self.llm_provider.generate(
            prompt=prompt,
            system_message="You are an executive summary writer. Be concise and highlight key points."
        )
        
        return summary

