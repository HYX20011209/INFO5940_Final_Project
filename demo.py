"""
Demo script showcasing the Multi-Agent Task Planner capabilities.
Run this to see the system in action!
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import TaskManager
from src.utils import settings, get_logger
from src.ui.visualizer import create_complete_visualization

logger = get_logger(__name__)


async def run_demo():
    """Run a complete demonstration of the system."""
    
    print("=" * 70)
    print("🤖 MULTI-AGENT TASK PLANNER - DEMONSTRATION")
    print("=" * 70)
    print()
    
    # Check API key
    if not settings.openai_api_key or settings.openai_api_key == "sk-your-key-here":
        print("❌ ERROR: OpenAI API key not configured!")
        print()
        print("Please follow these steps:")
        print("1. Copy .env.example to .env")
        print("2. Add your OpenAI API key to .env")
        print("3. Run this demo again")
        return
    
    print("✓ Configuration loaded")
    print(f"✓ Model: {settings.openai_model}")
    print()
    
    # Initialize system
    print("Initializing Multi-Agent System...")
    task_manager = TaskManager(enable_tools=True)
    print("✓ System initialized")
    print()
    
    # Demo scenarios
    scenarios = [
        {
            "name": "Simple Weather Query",
            "request": "What's the weather like in Tokyo today? Should I bring an umbrella?",
            "description": "Demonstrates: Tool calling, simple reasoning"
        },
        {
            "name": "Complex Travel Planning",
            "request": "Plan a 3-day trip to San Francisco for a tech enthusiast with a budget of $1500",
            "description": "Demonstrates: Task decomposition, multi-step planning, synthesis"
        }
    ]
    
    # Let user choose
    print("Available Demo Scenarios:")
    print()
    for i, scenario in enumerate(scenarios, 1):
        print(f"{i}. {scenario['name']}")
        print(f"   Request: \"{scenario['request']}\"")
        print(f"   {scenario['description']}")
        print()
    
    choice = input("Choose a scenario (1-2) or press Enter for scenario 1: ").strip()
    
    if not choice:
        choice = "1"
    
    try:
        scenario_idx = int(choice) - 1
        if scenario_idx < 0 or scenario_idx >= len(scenarios):
            scenario_idx = 0
    except ValueError:
        scenario_idx = 0
    
    selected_scenario = scenarios[scenario_idx]
    
    print()
    print("=" * 70)
    print(f"Running: {selected_scenario['name']}")
    print("=" * 70)
    print()
    print(f"📝 Request: {selected_scenario['request']}")
    print()
    print("⏳ Processing... (this may take 20-40 seconds)")
    print()
    
    # Execute task
    try:
        result = await task_manager.execute_task(selected_scenario['request'])
        
        if result.get("success"):
            print()
            print("=" * 70)
            print("✅ TASK COMPLETED SUCCESSFULLY")
            print("=" * 70)
            print()
            
            # Show final output
            print("📋 FINAL OUTPUT:")
            print("-" * 70)
            print(result.get("final_output", "No output"))
            print("-" * 70)
            print()
            
            # Show statistics
            print("📊 EXECUTION STATISTICS:")
            print(f"  • Total Time: {result.get('execution_time_seconds', 0):.2f}s")
            print(f"  • Subtasks: {len(result.get('plan', {}).get('subtasks', []))}")
            print(f"  • Sources: {', '.join(result.get('sources', ['None']))}")
            print()
            
            # Show execution log
            print("📝 EXECUTION LOG:")
            execution_log = result.get("execution_log", [])
            for event in execution_log:
                event_type = event.get("event", "")
                timestamp = event.get("timestamp", "")[:19]  # Just datetime part
                print(f"  • [{timestamp}] {event_type}")
            print()
            
            # Generate visualization
            print("=" * 70)
            print("🎨 GENERATING VISUALIZATION REPORT...")
            print("=" * 70)
            print()
            
            viz_report = create_complete_visualization(result)
            
            # Save to file
            report_file = Path("demo_report.md")
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(viz_report)
            
            print(f"✓ Visualization report saved to: {report_file}")
            print()
            print("You can view this report in any markdown viewer or:")
            print(f"  cat {report_file}")
            print()
            
            # Success message
            print("=" * 70)
            print("🎉 DEMONSTRATION COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print()
            print("What happened:")
            print("  1. ✅ Task was analyzed and broken down into subtasks")
            print("  2. ✅ Multiple agents worked together to gather information")
            print("  3. ✅ Results were synthesized into a coherent output")
            print("  4. ✅ Execution was logged and visualized")
            print()
            print("Next steps:")
            print("  • Try the Streamlit UI: streamlit run src/app.py")
            print("  • Run examples: python examples/example_trip.py")
            print("  • Read docs: cat QUICKSTART.md")
            print()
            
        else:
            print()
            print("❌ TASK FAILED")
            print(f"Error: {result.get('error', 'Unknown error')}")
            print()
    
    except KeyboardInterrupt:
        print()
        print("⚠️  Demo interrupted by user")
        print()
    except Exception as e:
        print()
        print(f"❌ Error during demonstration: {e}")
        logger.error(f"Demo error: {e}", exc_info=True)
        print()


def main():
    """Main entry point."""
    try:
        asyncio.run(run_demo())
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

