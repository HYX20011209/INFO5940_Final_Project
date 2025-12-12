"""
Researcher Agent - Responsible for information gathering and tool usage.
"""

import json
from typing import Dict, Any, List, Optional

from .base import BaseAgent, AgentRole, Task
from ..llm import BaseLLMProvider
from ..tools.registry import ToolRegistry
from ..utils import get_logger

logger = get_logger(__name__)


class ResearcherAgent(BaseAgent):
    """Agent responsible for gathering information and calling tools."""
    
    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        tool_registry: ToolRegistry,
        name: str = "Researcher"
    ):
        """
        Initialize the Researcher agent.
        
        Args:
            llm_provider: LLM provider instance
            tool_registry: Tool registry for accessing tools
            name: Agent name
        """
        super().__init__(
            name=name,
            role=AgentRole.RESEARCHER,
            llm_provider=llm_provider
        )
        self.tool_registry = tool_registry
    
    def _default_system_prompt(self) -> str:
        return """You are an expert research agent. Your role is to:
1. Understand research requests and identify what information is needed
2. Use available tools to gather information
3. Synthesize and summarize findings
4. Cite sources and verify data quality

When given a research task, you should:
- Identify what tools or data sources would be most relevant
- Call appropriate tools to gather information
- Organize and summarize the findings
- Provide clear citations and data provenance

You have access to various tools. Always use tools when applicable rather than making up information.

Critical scope rule:
- If task parameters include 'location_scope' or 'location', you MUST keep all web searches strictly within that scope.
- Every web_search query MUST include the scope string (append it if needed).
- Never switch destinations (e.g., don't search Italy/Louvre when planning Florida)."""
    
    async def process(self, task: Task) -> Dict[str, Any]:
        """
        Process a research task.
        
        Args:
            task: Research task to process
        
        Returns:
            Research results
        """
        self.log_task_start(task)
        
        try:
            # Determine if tool use is needed
            tools_available = self.tool_registry.to_openai_format()
            
            if not tools_available:
                # No tools available, use pure LLM reasoning
                result = await self._research_without_tools(task)
            else:
                # Try to use tools
                result = await self._research_with_tools(task, tools_available)
            
            self.log_task_complete(task)
            return result
        
        except Exception as e:
            logger.error(f"Research failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _research_with_tools(
        self,
        task: Task,
        tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Conduct research using available tools.
        
        Args:
            task: Task to research
            tools: Available tools
        
        Returns:
            Research results
        """
        # Build research prompt
        prompt = self._build_research_prompt(task)
        
        # Get LLM response with tool calling
        llm_response = await self.llm_provider.generate_with_tools(
            prompt=prompt,
            tools=tools,
            system_message=self.system_prompt
        )
        
        findings = []
        tool_results = []
        location_scope = ""
        if isinstance(task.parameters, dict):
            location_scope = (task.parameters.get("location_scope") or task.parameters.get("location") or "").strip()
        
        # Execute tool calls if any
        if llm_response.get("tool_calls"):
            for tool_call in llm_response["tool_calls"]:
                tool_name = tool_call["name"]
                tool_args = tool_call["arguments"]
                
                # Enforce scope in web_search queries to prevent drift
                if tool_name == "web_search" and isinstance(tool_args, dict):
                    q = str(tool_args.get("query") or "").strip()
                    if location_scope and location_scope.lower() not in q.lower():
                        tool_args["query"] = f"{q} {location_scope}".strip()

                logger.info(f"Executing tool: {tool_name} with args: {tool_args}")
                
                # Execute the tool
                try:
                    tool_result = await self.tool_registry.execute_tool(
                        tool_name,
                        **tool_args
                    )
                except Exception as e:
                    tool_result = {"success": False, "error": str(e)}
                
                tool_results.append({
                    "tool": tool_name,
                    "arguments": tool_args,
                    "result": tool_result
                })
                
                # Add to findings
                if tool_result.get("success"):
                    findings.append({
                        "source": tool_name,
                        "data": tool_result
                    })
        
        # Synthesize findings
        if findings:
            summary = await self._summarize_findings(task, findings)
        else:
            summary = llm_response.get("content", "No specific findings.")
        
        return {
            "success": True,
            "task_id": task.id,
            "findings": findings,
            "tool_calls": tool_results,
            "summary": summary,
            "sources": [f["source"] for f in findings]
        }
    
    async def _research_without_tools(self, task: Task) -> Dict[str, Any]:
        """
        Conduct research without tools (pure LLM reasoning).
        
        Args:
            task: Task to research
        
        Returns:
            Research results
        """
        prompt = self._build_research_prompt(task)
        prompt += "\n\nNote: No external tools are available. Provide your best analysis based on your training data."
        
        response = await self.generate_response(prompt, use_history=False)
        
        return {
            "success": True,
            "task_id": task.id,
            "findings": [],
            "tool_calls": [],
            "summary": response,
            "sources": ["LLM Knowledge Base"],
            "note": "No external tools used"
        }
    
    def _build_research_prompt(self, task: Task) -> str:
        """Build the research prompt."""
        prompt = f"""Please research the following:

Task: {task.description}

Type: {task.type}

Parameters: {json.dumps(task.parameters, indent=2)}

Gather relevant information using available tools if applicable. Provide a comprehensive summary of your findings."""
        
        return prompt
    
    async def _summarize_findings(
        self,
        task: Task,
        findings: List[Dict[str, Any]]
    ) -> str:
        """
        Summarize research findings.
        
        Args:
            task: Original task
            findings: List of findings
        
        Returns:
            Summary text
        """
        findings_text = "\n\n".join([
            f"From {f['source']}:\n{json.dumps(f['data'], indent=2)}"
            for f in findings
        ])
        
        prompt = f"""Based on the following research findings, provide a clear and concise summary:

Original Task: {task.description}

Findings:
{findings_text}

Provide a well-structured summary that answers the research question."""
        
        summary = await self.llm_provider.generate(
            prompt=prompt,
            system_message="You are a research analyst. Summarize findings clearly and cite sources."
        )
        
        return summary

