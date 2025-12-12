"""
Streamlit web interface for the Multi-Agent Task Planner.
"""

import asyncio
import sys
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from datetime import datetime
import pydeck as pdk

from src.orchestrator import TaskManager
from src.utils import settings
from src.ui.visualizer import create_complete_visualization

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
        
        # Progress + streaming placeholders
        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        stream_placeholder = st.empty()
        final_output_placeholder = st.empty()

        # Streaming buffer in session state
        if "stream_text" not in st.session_state:
            st.session_state["stream_text"] = ""
        if "plan_subtasks_count" not in st.session_state:
            st.session_state["plan_subtasks_count"] = 0
        if "research_completed" not in st.session_state:
            st.session_state["research_completed"] = 0

        with progress_placeholder.container():
            st.info("🔄 Executing task... (streaming enabled)")
        
        try:
            # Create progress bar
            progress_bar = status_placeholder.progress(0)

            def stream_reset():
                st.session_state["stream_text"] = ""
                stream_placeholder.markdown("## 🧵 Streaming Output\n\n*(generating...)*")

            def stream_cb(delta: str):
                st.session_state["stream_text"] += delta
                stream_placeholder.markdown("## 🧵 Streaming Output\n\n" + st.session_state["stream_text"])

            def event_cb(event: dict):
                et = event.get("event")
                data = event.get("data", {}) or {}

                # Rough progress model
                if et == "planning_start":
                    progress_bar.progress(5)
                elif et == "planning_complete":
                    st.session_state["plan_subtasks_count"] = int(data.get("subtasks_count", 0) or 0)
                    st.session_state["research_completed"] = 0
                    progress_bar.progress(20)
                elif et == "research_complete":
                    st.session_state["research_completed"] += 1
                    total = max(1, st.session_state.get("plan_subtasks_count", 1))
                    # 20% -> 70%
                    pct = 20 + int(50 * (st.session_state["research_completed"] / total))
                    progress_bar.progress(min(70, pct))
                elif et == "synthesis_start":
                    progress_bar.progress(75)
                    stream_reset()
                elif et == "synthesis_complete":
                    progress_bar.progress(85)
                elif et == "critique_start":
                    progress_bar.progress(90)
                elif et == "critique_complete":
                    progress_bar.progress(95)
                elif et == "revision_research_start":
                    progress_bar.progress(92)
                elif et == "revision_research_complete":
                    progress_bar.progress(94)
            
            # Execute task
            async def run_task():
                return await task_manager.execute_task(
                    user_input,
                    event_callback=event_cb,
                    stream_callback=stream_cb,
                    stream_reset_callback=stream_reset,
                )
            
            # Run async task
            result = asyncio.run(run_task())
            progress_bar.progress(100)
            
            # Clear progress
            progress_placeholder.empty()
            status_placeholder.empty()
            
            # Display results
            if result.get("success"):
                st.success(f"✅ Task completed in {result.get('execution_time_seconds', 0):.2f}s")
                
                # Main output
                st.markdown("---")
                st.markdown("## 📋 Final Output")
                final_output_placeholder.markdown(result.get("final_output", "No output generated"))

                # Exports
                st.markdown("---")
                st.markdown("### ⬇️ Export")
                final_md = result.get("final_output", "")
                st.download_button(
                    "Download final_output.md",
                    data=final_md.encode("utf-8"),
                    file_name="final_output.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                st.download_button(
                    "Download result.json",
                    data=json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"),
                    file_name="result.json",
                    mime="application/json",
                    use_container_width=True,
                )
                viz_md = create_complete_visualization(result)
                st.download_button(
                    "Download visualization_report.md",
                    data=viz_md.encode("utf-8"),
                    file_name="visualization_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                
                # Sources
                sources = result.get("sources", [])
                if sources:
                    st.markdown("---")
                    st.markdown("### 📚 Information Sources")
                    for source in sources:
                        st.markdown(f"- {source}")

                # Map visualization (if directions polyline present)
                directions_polylines = []
                for rr in result.get("research_results", []) or []:
                    for tc in rr.get("tool_calls", []) or []:
                        if tc.get("tool") == "get_directions":
                            tr = (tc.get("result") or {})
                            if tr.get("success") and tr.get("polyline"):
                                directions_polylines.append(tr.get("polyline"))

                if directions_polylines:
                    st.markdown("---")
                    st.markdown("## 🗺️ Route Map")

                    from src.ui.polyline import decode_polyline

                    coords = decode_polyline(directions_polylines[0])
                    if coords:
                        # pydeck expects [lon, lat]
                        path = [[lng, lat] for (lat, lng) in coords]
                        center = path[len(path) // 2]

                        layer = pdk.Layer(
                            "PathLayer",
                            data=[{"path": path}],
                            get_path="path",
                            get_width=6,
                            get_color=[30, 136, 229],
                            width_min_pixels=2,
                        )
                        view_state = pdk.ViewState(
                            longitude=center[0],
                            latitude=center[1],
                            zoom=12,
                            pitch=0,
                        )
                        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state))
                    else:
                        st.info("Directions polyline present but failed to decode.")
                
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

