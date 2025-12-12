"""
Command-line interface for the Multi-Agent Task Planner.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.orchestrator import TaskManager
from src.utils import get_logger

logger = get_logger(__name__)


async def main():
    """Main CLI entry point."""
    print("=" * 60)
    print("🤖 Multi-Agent Task Planner - Command Line Interface")
    print("=" * 60)
    print()
    
    # Check for API key
    from src.utils import settings
    if not settings.openai_api_key or settings.openai_api_key == "sk-your-key-here":
        print("⚠️  ERROR: OpenAI API key not configured!")
        print("Please set OPENAI_API_KEY in your .env file")
        print()
        print("Example:")
        print("  cp .env.example .env")
        print("  # Edit .env and add your API key")
        return
    
    # Initialize task manager
    print("Initializing system...")
    task_manager = TaskManager()
    print("✓ System initialized")
    print()
    
    # Get user input
    print("Enter your task request (or 'quit' to exit):")
    print("Example: 'Plan a 3-day trip to New York with a budget of $2000'")
    print()
    
    while True:
        user_input = input(">>> ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! 👋")
            break
        
        print("\n" + "=" * 60)
        print("Processing your request...")
        print("=" * 60 + "\n")
        
        try:
            # Execute task
            result = await task_manager.execute_task(user_input)
            
            if result.get("success"):
                print("\n" + "=" * 60)
                print("✓ TASK COMPLETED")
                print("=" * 60 + "\n")
                
                print("📋 FINAL OUTPUT:\n")
                print(result.get("final_output", "No output generated"))
                
                print("\n" + "-" * 60)
                print(f"⏱️  Execution time: {result.get('execution_time_seconds', 0):.2f}s")
                
                sources = result.get("sources", [])
                if sources:
                    print(f"📚 Sources: {', '.join(sources)}")
                
                print("-" * 60 + "\n")
            else:
                print("\n❌ TASK FAILED")
                print(f"Error: {result.get('error', 'Unknown error')}\n")
        
        except KeyboardInterrupt:
            print("\n\nTask interrupted by user.")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            logger.error(f"Execution error: {e}", exc_info=True)
        
        print("Enter another task request (or 'quit' to exit):")
        print()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nExiting...")

