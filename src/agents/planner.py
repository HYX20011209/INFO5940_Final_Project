"""
Planner Agent - Responsible for task decomposition and planning.
"""

import json
from typing import Dict, Any, List
from datetime import datetime

from .base import BaseAgent, AgentRole, Task
from ..llm import BaseLLMProvider
from ..utils import get_logger

logger = get_logger(__name__)


class PlannerAgent(BaseAgent):
    """Agent responsible for breaking down complex tasks into subtasks."""
    
    def __init__(self, llm_provider: BaseLLMProvider, name: str = "Planner"):
        """
        Initialize the Planner agent.
        
        Args:
            llm_provider: LLM provider instance
            name: Agent name
        """
        super().__init__(
            name=name,
            role=AgentRole.PLANNER,
            llm_provider=llm_provider
        )
    
    def _default_system_prompt(self) -> str:
        return """You are an expert task planner. Your role is to:
1. Analyze user requests and identify key requirements
2. Break down complex goals into clear, actionable subtasks
3. Determine the logical order and dependencies between tasks
4. Specify what information or tools are needed for each subtask

When given a task, you should:
- Identify the main objective
- Extract key parameters (time, location, budget, preferences, etc.)
- Create a structured plan with subtasks
- Assign each subtask a type (research, calculation, routing, synthesis, etc.)

Routing requirement (IMPORTANT):
- If the user mentions commuting/routes/directions/transportation or asks to "provide important map routes",
  you MUST create 3-6 routing subtasks using the tool get_directions.
- Each routing subtask MUST include parameters: origin, destination, mode (driving|transit|walking), and optionally language.
- Choose the most important routes for the itinerary (e.g., city-to-city transfers and 1-2 key attraction commutes per city).

Tickets requirement (IMPORTANT):
- If the task is a travel plan with attractions/activities, create a research subtask to find official ticket/booking links
  for the top 3-6 attractions/activities mentioned in the itinerary.
- Prefer official sites; include direct URLs in the findings.

Always respond in JSON format with the following structure:
{
  "objective": "main goal description",
  "parameters": {
    "key": "value"
  },
  "subtasks": [
    {
      "id": "task_1",
      "description": "subtask description",
      "type": "research|calculation|routing|synthesis",
      "parameters": {
        "key": "value"
      },
      "depends_on": [],
      "priority": 1
    }
  ],
  "execution_order": ["task_1", "task_2", ...]
}"""
    
    async def process(self, task: Task) -> Dict[str, Any]:
        """
        Process a task and generate a plan.
        
        Args:
            task: Task to process
        
        Returns:
            Planning result with subtasks
        """
        self.log_task_start(task)
        
        # Build the prompt
        prompt = self._build_planning_prompt(task)
        
        try:
            # Generate plan
            # Use Responses JSON schema (via provider) to force strict JSON and avoid parse failures.
            response = await self.llm_provider.generate(
                prompt=prompt,
                system_message=self.system_prompt,
                temperature=0.0,
                json_schema={
                    "name": "task_plan",
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "objective": {"type": "string"},
                            "parameters": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {},
                                "required": []
                            },
                            "subtasks": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "id": {"type": "string"},
                                        "description": {"type": "string"},
                                        "type": {"type": "string"},
                                        "parameters": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "properties": {},
                                            "required": []
                                        },
                                        "depends_on": {"type": "array", "items": {"type": "string"}},
                                        "priority": {"type": "integer"},
                                    },
                                    "required": ["id", "description", "type", "parameters", "depends_on", "priority"]
                                }
                            },
                            "execution_order": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["objective", "parameters", "subtasks", "execution_order"]
                    },
                    "strict": True
                }
            )
            
            # Parse the response
            plan = self._parse_plan_response(response)
            
            # Convert plan to Task objects
            subtasks = self._create_subtasks(plan, task.id)
            
            result = {
                "success": True,
                "objective": plan.get("objective", task.description),
                "parameters": plan.get("parameters", {}),
                "subtasks": subtasks,
                "execution_order": plan.get("execution_order", []),
                "raw_plan": plan
            }
            
            self.log_task_complete(task)
            return result
        
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _build_planning_prompt(self, task: Task) -> str:
        """Build the planning prompt."""
        prompt = f"""Please analyze the following task and create a detailed execution plan:

Task: {task.description}

Parameters: {json.dumps(task.parameters, indent=2)}

Create a comprehensive plan that breaks this task down into executable subtasks.
Consider what information needs to be gathered, what tools might be needed, and how results should be synthesized."""
        
        return prompt
    
    def _parse_plan_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the LLM response into a structured plan.
        
        Args:
            response: LLM response
        
        Returns:
            Structured plan dictionary
        """
        try:
            # Try to extract JSON from the response
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            else:
                json_str = response.strip()

            # Robust fallback: extract first JSON object if extra text sneaks in
            if not json_str.startswith("{"):
                start = json_str.find("{")
                end = json_str.rfind("}")
                if start != -1 and end != -1 and end > start:
                    json_str = json_str[start:end + 1]
            
            plan = json.loads(json_str)
            return plan
        
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            # Fallback: create a simple plan
            return {
                "objective": "Analyze and complete the task",
                "parameters": {},
                "subtasks": [
                    {
                        "id": "research_1",
                        "description": "Research information related to the task",
                        "type": "research",
                        "depends_on": [],
                        "priority": 1
                    }
                ],
                "execution_order": ["research_1"]
            }
    
    def _create_subtasks(
        self,
        plan: Dict[str, Any],
        parent_id: str
    ) -> List[Dict[str, Any]]:
        """
        Create Task objects from the plan.
        
        Args:
            plan: Structured plan
            parent_id: Parent task ID
        
        Returns:
            List of subtask dictionaries
        """
        subtasks = []
        
        for subtask_def in plan.get("subtasks", []):
            subtask = Task(
                id=subtask_def.get("id", f"subtask_{len(subtasks)}"),
                description=subtask_def.get("description", ""),
                type=subtask_def.get("type", "general"),
                parameters=subtask_def.get("parameters", {}),
                depends_on=subtask_def.get("depends_on", []) or [],
                priority=int(subtask_def.get("priority", 1) or 1),
                parent_id=parent_id,
                status="pending"
            )
            subtasks.append(subtask.to_dict())
        
        return subtasks

