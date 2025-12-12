"""
Streamlit web interface for the Multi-Agent Task Planner.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from datetime import datetime

from src.orchestrator import TaskManager
from src.utils import settings

# Page configuration
st.set_page_config(
    page_title="Multi-Agent Task Planner",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .execution-log {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        font-family: monospace;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


def check_api_key():
    """Check if API key is configured."""
    if not settings.openai_api_key or settings.openai_api_key == "sk-your-key-here":
        return False
    return True


@st.cache_resource
def get_task_manager():
    """Get or create task manager instance."""
    return TaskManager()


def render_sidebar():
    """Render the sidebar with settings and info."""
    with st.sidebar:
        st.title("⚙️ Settings")
        
        # API Status
        st.subheader("🔑 API Status")
        if check_api_key():
            st.success("✓ API Key Configured")
        else:
            st.error("✗ API Key Not Configured")
            st.info("Please set OPENAI_API_KEY in your .env file")
        
        st.divider()
        
        # Model Configuration
        st.subheader("🤖 Model Configuration")
        st.text(f"Model: {settings.openai_model}")
        st.text(f"Temperature: {settings.openai_temperature}")
        st.text(f"Max Tokens: {settings.openai_max_tokens}")
        
        st.divider()
        
        # Available Tools
        st.subheader("🛠️ Available Tools")
        # Ensure TaskManager (and its tool registration) is initialized so tools show up here.
        _ = get_task_manager()
        from src.tools.registry import tool_registry
        tools = tool_registry.list_tools()
        if tools:
            for tool in tools:
                st.text(f"• {tool}")
        else:
            st.text("No tools registered")
        
        st.divider()
        
        # Examples
        st.subheader("💡 Example Queries")
        st.markdown("""
        - Plan a 3-day trip to New York
        - What's the weather in Tokyo?
        - Help me organize a team meeting
        - Create a study plan for learning Python
        """)
        
        st.divider()
        
        # About
        st.subheader("ℹ️ About")
        st.markdown("""
        **Multi-Agent Task Planner** v0.1.0
        
        A collaborative AI system using multiple specialized agents to plan and execute complex tasks.
        
        [Documentation](https://github.com) | [Report Issue](https://github.com)
        """)


def render_execution_log(execution_log):
    """Render execution log."""
    if not execution_log:
        return
    
    st.subheader("📊 Execution Log")
    
    for event in execution_log:
        timestamp = event.get("timestamp", "")
        event_type = event.get("event", "")
        data = event.get("data", {})
        
        # Format timestamp
        try:
            dt = datetime.fromisoformat(timestamp)
            time_str = dt.strftime("%H:%M:%S")
        except:
            time_str = timestamp
        
        # Event icon
        icon = {
            "planning_start": "🎯",
            "planning_complete": "✓",
            "research_start": "🔍",
            "research_complete": "✓",
            "synthesis_start": "📝",
            "synthesis_complete": "✓"
        }.get(event_type, "•")
        
        # Display event
        with st.container():
            col1, col2 = st.columns([1, 5])
            with col1:
                st.text(time_str)
            with col2:
                st.text(f"{icon} {event_type}")
                if data:
                    with st.expander("Details"):
                        st.json(data)


def main():
    """Main Streamlit app."""
    # Header
    st.markdown('<div class="main-header">🤖 Multi-Agent Task Planner</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Render sidebar
    render_sidebar()
    
    # Check API key
    if not check_api_key():
        st.error("⚠️ OpenAI API key not configured. Please check the sidebar for instructions.")
        return
    
    # Main content
    st.markdown("### 📝 Enter Your Task Request")
    st.markdown("Describe what you want to accomplish, and the AI agents will work together to create a plan.")
    
    # Input area
    user_input = st.text_area(
        "Task Description",
        placeholder="Example: Plan a 3-day trip to San Francisco with a budget of $1500",
        height=100,
        label_visibility="collapsed"
    )
    
    # Advanced options (collapsible)
    with st.expander("⚙️ Advanced Options"):
        col1, col2 = st.columns(2)
        with col1:
            show_log = st.checkbox("Show execution log", value=True)
            show_plan = st.checkbox("Show detailed plan", value=True)
        with col2:
            show_research = st.checkbox("Show research results", value=False)
            show_critique = st.checkbox("Show critic report", value=True)
            show_raw = st.checkbox("Show raw data", value=False)
    
    # Execute button
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        execute_button = st.button("🚀 Execute Task", type="primary", use_container_width=True)
    
    # Execute task
    if execute_button and user_input:
        # Initialize task manager
        task_manager = get_task_manager()
        
        # Progress indicator
        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        
        with progress_placeholder.container():
            st.info("🔄 Executing task... This may take 20-30 seconds.")
        
        try:
            # Create progress bar
            progress_bar = status_placeholder.progress(0)
            
            # Execute task
            async def run_task():
                return await task_manager.execute_task(user_input)
            
            # Run async task
            result = asyncio.run(run_task())
            
            # Clear progress
            progress_placeholder.empty()
            status_placeholder.empty()
            
            # Display results
            if result.get("success"):
                st.success(f"✅ Task completed in {result.get('execution_time_seconds', 0):.2f}s")
                
                # Main output
                st.markdown("---")
                st.markdown("## 📋 Final Output")
                st.markdown(result.get("final_output", "No output generated"))
                
                # Sources
                sources = result.get("sources", [])
                if sources:
                    st.markdown("---")
                    st.markdown("### 📚 Information Sources")
                    for source in sources:
                        st.markdown(f"- {source}")
                
                # Additional information
                st.markdown("---")
                
                # Create tabs for different views
                tabs = []
                tab_names = []
                
                if show_plan:
                    tab_names.append("📊 Plan")
                if show_log:
                    tab_names.append("📝 Execution Log")
                if show_research:
                    tab_names.append("🔍 Research Results")
                if show_critique:
                    tab_names.append("🧐 Critique")
                if show_raw:
                    tab_names.append("💾 Raw Data")
                
                if tab_names:
                    tabs = st.tabs(tab_names)
                    tab_idx = 0
                    
                    if show_plan:
                        with tabs[tab_idx]:
                            plan = result.get("plan", {})
                            st.json(plan)
                        tab_idx += 1
                    
                    if show_log:
                        with tabs[tab_idx]:
                            render_execution_log(result.get("execution_log", []))
                        tab_idx += 1
                    
                    if show_research:
                        with tabs[tab_idx]:
                            st.json(result.get("research_results", []))
                        tab_idx += 1

                    if show_critique:
                        with tabs[tab_idx]:
                            critique = result.get("critique")
                            revisions = result.get("revisions", [])
                            if critique:
                                st.subheader("Critic Result")
                                st.json(critique)
                            else:
                                st.info("No critic report available (enable_critic_agent may be off).")
                            if revisions:
                                st.subheader("Revisions")
                                st.json(revisions)
                        tab_idx += 1
                    
                    if show_raw:
                        with tabs[tab_idx]:
                            st.json(result)
            else:
                st.error(f"❌ Task failed: {result.get('error', 'Unknown error')}")
                with st.expander("Error Details"):
                    st.json(result)
        
        except Exception as e:
            progress_placeholder.empty()
            status_placeholder.empty()
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)
    
    elif execute_button and not user_input:
        st.warning("⚠️ Please enter a task description.")


if __name__ == "__main__":
    main()

