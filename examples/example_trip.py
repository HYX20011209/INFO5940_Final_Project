"""
Example: Trip Planning
Demonstrates using the multi-agent system to plan a trip.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import TaskManager


async def main():
    """Run trip planning example."""
    print("=" * 60)
    print("Example: Trip Planning")
    print("=" * 60)
    print()
    
    # Initialize task manager
    task_manager = TaskManager()
    
    # Example request
    user_request = "Plan a 3-day trip to San Francisco with a budget of $1500. I'm interested in technology museums and good food."
    
    print(f"Request: {user_request}")
    print()
    print("Processing...")
    print()
    
    # Execute task
    result = await task_manager.execute_task(user_request)
    
    if result.get("success"):
        print("✓ SUCCESS")
        print()
        print("=" * 60)
        print("FINAL OUTPUT")
        print("=" * 60)
        print()
        print(result.get("final_output", ""))
        print()
        print("=" * 60)
        print(f"Execution time: {result.get('execution_time_seconds', 0):.2f}s")
        print(f"Sources: {', '.join(result.get('sources', []))}")
        print("=" * 60)
    else:
        print(f"✗ FAILED: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    asyncio.run(main())

