"""
Visualization utilities for task trees and execution flows.
"""

from typing import Dict, Any, List, Optional
import json


class TaskTreeVisualizer:
    """Visualizer for task execution trees and flows."""
    
    @staticmethod
    def create_mermaid_diagram(
        plan: Dict[str, Any],
        execution_log: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Create a Mermaid diagram of the task tree.
        
        Args:
            plan: Planning result
            execution_log: Optional execution log
        
        Returns:
            Mermaid diagram syntax
        """
        lines = ["```mermaid", "graph TD"]
        
        # Root node
        objective = plan.get("objective", "Task")
        lines.append(f'    ROOT["🎯 {objective[:30]}..."]')
        
        # Subtasks
        subtasks = plan.get("subtasks", [])
        for i, subtask in enumerate(subtasks):
            task_id = subtask.get("id", f"task_{i}")
            description = subtask.get("description", "Subtask")[:30]
            task_type = subtask.get("type", "general")
            
            # Icon based on type
            icon = {
                "research": "🔍",
                "calculation": "🔢",
                "synthesis": "📝",
                "analysis": "📊"
            }.get(task_type, "📌")
            
            # Node
            lines.append(f'    {task_id}["{icon} {description}..."]')
            lines.append(f'    ROOT --> {task_id}')
            
            # Status indicator from execution log
            if execution_log:
                for event in execution_log:
                    if event.get("data", {}).get("task_id") == task_id:
                        if event.get("event") == "research_complete":
                            lines.append(f'    {task_id}:::completed')
        
        # Styling
        lines.extend([
            "    classDef completed fill:#90EE90,stroke:#006400",
            "    classDef pending fill:#FFD700,stroke:#FF8C00",
            "    classDef failed fill:#FF6B6B,stroke:#8B0000",
            "```"
        ])
        
        return "\n".join(lines)
    
    @staticmethod
    def create_execution_timeline(
        execution_log: List[Dict[str, Any]]
    ) -> str:
        """
        Create a text-based timeline of execution.
        
        Args:
            execution_log: Execution log
        
        Returns:
            Formatted timeline
        """
        lines = ["## 📊 Execution Timeline\n"]
        
        for i, event in enumerate(execution_log):
            timestamp = event.get("timestamp", "")
            event_type = event.get("event", "")
            data = event.get("data", {})
            
            # Format timestamp
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(timestamp)
                time_str = dt.strftime("%H:%M:%S")
            except:
                time_str = timestamp[:8] if len(timestamp) > 8 else timestamp
            
            # Icon
            icon = {
                "planning_start": "🎯",
                "planning_complete": "✅",
                "research_start": "🔍",
                "research_complete": "✅",
                "synthesis_start": "📝",
                "synthesis_complete": "✅"
            }.get(event_type, "•")
            
            # Event name
            event_name = event_type.replace("_", " ").title()
            
            # Format line
            lines.append(f"**{time_str}** {icon} {event_name}")
            
            # Add details
            if "subtasks_count" in data:
                lines.append(f"  - Created {data['subtasks_count']} subtasks")
            if "sources" in data:
                sources = data["sources"]
                if sources:
                    lines.append(f"  - Sources: {', '.join(sources)}")
            
            lines.append("")
        
        return "\n".join(lines)
    
    @staticmethod
    def create_agent_flow_diagram(
        execution_log: List[Dict[str, Any]]
    ) -> str:
        """
        Create a diagram showing agent collaboration flow.
        
        Args:
            execution_log: Execution log
        
        Returns:
            Mermaid sequence diagram
        """
        lines = ["```mermaid", "sequenceDiagram"]
        lines.append("    participant User")
        lines.append("    participant Planner")
        lines.append("    participant Researcher")
        lines.append("    participant Synthesizer")
        
        for event in execution_log:
            event_type = event.get("event", "")
            
            if event_type == "planning_start":
                lines.append("    User->>Planner: Submit task")
            elif event_type == "planning_complete":
                lines.append("    Planner->>Researcher: Assign subtasks")
            elif event_type == "research_start":
                lines.append("    Researcher->>Researcher: Gather information")
            elif event_type == "research_complete":
                lines.append("    Researcher->>Synthesizer: Send results")
            elif event_type == "synthesis_complete":
                lines.append("    Synthesizer->>User: Return final output")
        
        lines.append("```")
        return "\n".join(lines)
    
    @staticmethod
    def format_plan_as_table(plan: Dict[str, Any]) -> str:
        """
        Format plan as a markdown table.
        
        Args:
            plan: Planning result
        
        Returns:
            Markdown table
        """
        lines = ["## 📋 Task Plan\n"]
        lines.append("| # | Task | Type | Status |")
        lines.append("|---|------|------|--------|")
        
        subtasks = plan.get("subtasks", [])
        for i, subtask in enumerate(subtasks, 1):
            description = subtask.get("description", "N/A")[:50]
            task_type = subtask.get("type", "general")
            status = subtask.get("status", "pending")
            
            status_icon = {
                "pending": "⏳",
                "in_progress": "🔄",
                "completed": "✅",
                "failed": "❌"
            }.get(status, "❓")
            
            lines.append(f"| {i} | {description} | {task_type} | {status_icon} {status} |")
        
        return "\n".join(lines)
    
    @staticmethod
    def create_statistics_summary(
        result: Dict[str, Any]
    ) -> str:
        """
        Create a summary of execution statistics.
        
        Args:
            result: Complete execution result
        
        Returns:
            Formatted statistics
        """
        lines = ["## 📈 Execution Statistics\n"]
        
        # Execution time
        exec_time = result.get("execution_time_seconds", 0)
        lines.append(f"- ⏱️  **Total Time**: {exec_time:.2f} seconds")
        
        # Subtasks
        plan = result.get("plan", {})
        subtasks = plan.get("subtasks", [])
        lines.append(f"- 📌 **Subtasks Created**: {len(subtasks)}")
        
        # Research results
        research_results = result.get("research_results", [])
        lines.append(f"- 🔍 **Research Tasks**: {len(research_results)}")
        
        # Sources
        sources = result.get("sources", [])
        lines.append(f"- 📚 **Information Sources**: {len(sources)}")
        if sources:
            lines.append(f"  - {', '.join(sources)}")
        
        # Success rate
        successful_research = sum(1 for r in research_results if r.get("success"))
        if research_results:
            success_rate = (successful_research / len(research_results)) * 100
            lines.append(f"- ✅ **Success Rate**: {success_rate:.0f}%")
        
        return "\n".join(lines)


def create_complete_visualization(result: Dict[str, Any]) -> str:
    """
    Create a complete visualization of the execution.
    
    Args:
        result: Complete execution result
    
    Returns:
        Complete visualization markdown
    """
    viz = TaskTreeVisualizer()
    
    sections = []
    
    # Title
    sections.append("# 🤖 Multi-Agent Execution Report\n")
    
    # Statistics
    sections.append(viz.create_statistics_summary(result))
    sections.append("\n---\n")
    
    # Task plan
    plan = result.get("plan", {})
    sections.append(viz.format_plan_as_table(plan))
    sections.append("\n---\n")
    
    # Task tree
    execution_log = result.get("execution_log", [])
    sections.append("## 🌲 Task Tree\n")
    sections.append(viz.create_mermaid_diagram(plan, execution_log))
    sections.append("\n---\n")
    
    # Timeline
    sections.append(viz.create_execution_timeline(execution_log))
    sections.append("\n---\n")
    
    # Agent flow
    sections.append("## 🔄 Agent Collaboration Flow\n")
    sections.append(viz.create_agent_flow_diagram(execution_log))

    # Critic (optional)
    critique = result.get("critique")
    revisions = result.get("revisions", [])
    if critique or revisions:
        sections.append("\n---\n")
        sections.append("## 🧐 Critic Report\n")
        if critique:
            sections.append("### Latest Critique\n")
            sections.append("```json")
            sections.append(json.dumps(critique, indent=2))
            sections.append("```")
        if revisions:
            sections.append("\n### Revisions\n")
            sections.append("```json")
            sections.append(json.dumps(revisions, indent=2))
            sections.append("```")
    
    return "\n".join(sections)

