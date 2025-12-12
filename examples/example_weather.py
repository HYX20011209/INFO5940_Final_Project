"""
Example: Weather Query
Demonstrates tool usage with weather queries.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import TaskManager


async def main():
    """Run weather query example."""
    print("=" * 60)
    print("Example: Weather Query")
    print("=" * 60)
    print()
    
    # Initialize task manager
    task_manager = TaskManager()
    
    # Example requests
    requests = [
        "What's the weather like in Tokyo today?",
        "Tell me about the weather conditions in London and recommend outdoor activities",
        "Compare the weather in New York and Los Angeles"
    ]
    
    for i, request in enumerate(requests, 1):
        print(f"\n{'=' * 60}")
        print(f"Query {i}: {request}")
        print('=' * 60)
        print()
        
        # Execute task
        result = await task_manager.execute_task(request)
        
        if result.get("success"):
            print(result.get("final_output", ""))
            print()
            print(f"⏱️  Time: {result.get('execution_time_seconds', 0):.2f}s")
        else:
            print(f"✗ Error: {result.get('error', '')}")
        
        print()


if __name__ == "__main__":
    asyncio.run(main())

