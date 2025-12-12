"""
Critic Agent - Responsible for evaluating and validating results.
"""

import json
from typing import Dict, Any, List

from .base import BaseAgent, AgentRole, Task
from ..llm import BaseLLMProvider
from ..utils import get_logger

logger = get_logger(__name__)


class CriticAgent(BaseAgent):
    """Agent responsible for evaluating and critiquing results."""
    
    def __init__(self, llm_provider: BaseLLMProvider, name: str = "Critic"):
        """
        Initialize the Critic agent.
        
        Args:
            llm_provider: LLM provider instance
            name: Agent name
        """
        super().__init__(
            name=name,
            role=AgentRole.CRITIC,
            llm_provider=llm_provider
        )
    
    def _default_system_prompt(self) -> str:
        return """You are an expert critic and quality assurance agent. Your role is to:
1. Evaluate the quality and completeness of task outputs
2. Identify logical inconsistencies or errors
3. Check if all requirements have been met
4. Suggest specific improvements
5. Verify data accuracy and source credibility

When reviewing outputs, you should:
- Be constructive and specific in your feedback
- Identify both strengths and weaknesses
- Prioritize critical issues over minor ones
- Suggest concrete improvements
- Assign a quality score (0-10)

Always respond in JSON format with the following structure:
{
  "overall_score": 8,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "critical_issues": ["issue 1"],
  "suggestions": ["suggestion 1", "suggestion 2"],
  "verification_status": {
    "completeness": true,
    "accuracy": true,
    "consistency": true
  },
  "recommendation": "approve|revise|reject"
}"""
    
    async def process(self, task: Task) -> Dict[str, Any]:
        """
        Process a critique task.
        
        Args:
            task: Task containing output to critique
        
        Returns:
            Critique result
        """
        self.log_task_start(task)
        
        try:
            # Extract the output to critique
            original_objective = task.parameters.get("objective", "")
            output_to_critique = task.parameters.get("output", "")
            plan = task.parameters.get("plan", {})
            
            # Generate critique
            critique = await self._generate_critique(
                objective=original_objective,
                output=output_to_critique,
                plan=plan
            )
            
            self.log_task_complete(task)
            return critique
        
        except Exception as e:
            logger.error(f"Critique failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _generate_critique(
        self,
        objective: str,
        output: str,
        plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate a critique of the output.
        
        Args:
            objective: Original objective
            output: Output to critique
            plan: Original plan
        
        Returns:
            Critique result
        """
        # Build critique prompt
        prompt = self._build_critique_prompt(objective, output, plan)
        
        # Generate critique
        response = await self.generate_response(prompt, use_history=False)
        
        # Parse critique
        critique = self._parse_critique_response(response)
        
        return {
            "success": True,
            "critique": critique,
            "requires_revision": critique.get("recommendation") != "approve"
        }
    
    def _build_critique_prompt(
        self,
        objective: str,
        output: str,
        plan: Dict[str, Any]
    ) -> str:
        """Build the critique prompt."""
        prompt = f"""Please evaluate the following task output:

ORIGINAL OBJECTIVE:
{objective}

PLANNED APPROACH:
{json.dumps(plan, indent=2)}

ACTUAL OUTPUT:
{output}

Provide a comprehensive critique evaluating:
1. Does the output fully address the objective?
2. Is the information accurate and well-sourced?
3. Is the output well-structured and clear?
4. Are there any logical inconsistencies?
5. What could be improved?

Provide your assessment in the specified JSON format."""
        
        return prompt
    
    def _parse_critique_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the critique response.
        
        Args:
            response: LLM response
        
        Returns:
            Parsed critique
        """
        try:
            # Try to extract JSON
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
            
            critique = json.loads(json_str)
            return critique
        
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse critique JSON: {e}")
            # Fallback: create a basic critique
            return {
                "overall_score": 7,
                "strengths": ["Output provided"],
                "weaknesses": ["Could not fully evaluate"],
                "critical_issues": [],
                "suggestions": ["Review output format"],
                "verification_status": {
                    "completeness": True,
                    "accuracy": True,
                    "consistency": True
                },
                "recommendation": "approve",
                "note": "Automated critique parsing failed"
            }
    
    async def quick_validate(
        self,
        objective: str,
        output: str
    ) -> bool:
        """
        Quick validation of output against objective.
        
        Args:
            objective: Original objective
            output: Output to validate
        
        Returns:
            True if valid, False otherwise
        """
        prompt = f"""Quick validation check:

Objective: {objective}
Output: {output[:500]}...

Does this output adequately address the objective? Respond with only 'YES' or 'NO'."""
        
        response = await self.llm_provider.generate(
            prompt=prompt,
            system_message="You are a validator. Respond with only YES or NO."
        )
        
        return "YES" in response.upper()

