"""
FastAPI backend for the Multi-Agent Task Planner.

Provides:
- REST endpoint to execute tasks (non-stream)
- WebSocket endpoint for streaming tokens + execution events
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.orchestrator import TaskManager
from src.tools.registry import tool_registry
from src.ui.visualizer import create_complete_visualization
from src.utils import settings, get_logger

logger = get_logger(__name__)

app = FastAPI(title="Multi-Agent Task Planner API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExecuteRequest(BaseModel):
    request: str = Field(..., description="User task request")


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"ok": True}


@app.get("/meta")
async def meta() -> Dict[str, Any]:
    # Ensure tools registered
    _ = TaskManager(enable_tools=True)
    return {
        "model": settings.openai_model,
        "temperature": settings.openai_temperature,
        "max_tokens": settings.openai_max_tokens,
        "tools": sorted(tool_registry.list_tools()),
        "enable_rag": settings.enable_rag,
        "enable_critic_agent": settings.enable_critic_agent,
    }


@app.post("/execute")
async def execute(req: ExecuteRequest) -> Dict[str, Any]:
    tm = TaskManager(enable_tools=True)
    result = await tm.execute_task(req.request)
    viz_md = create_complete_visualization(result)
    return {"result": result, "visualization_report_md": viz_md}


@app.websocket("/ws/execute")
async def ws_execute(ws: WebSocket) -> None:
    await ws.accept()
    tm = TaskManager(enable_tools=True)

    async def safe_send(payload: Dict[str, Any]) -> None:
        try:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception as e:
            logger.warning(f"WebSocket send failed: {e}")

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                await safe_send({"type": "error", "error": "Invalid JSON"})
                continue

            user_request = (msg.get("request") or "").strip()
            if not user_request:
                await safe_send({"type": "error", "error": "Empty request"})
                continue

            await safe_send({"type": "start"})

            def event_cb(event: Dict[str, Any]) -> None:
                asyncio.create_task(safe_send({"type": "event", "data": event}))

            def stream_reset() -> None:
                asyncio.create_task(safe_send({"type": "reset"}))

            def stream_delta(delta: str) -> None:
                asyncio.create_task(safe_send({"type": "delta", "data": delta}))

            try:
                result = await tm.execute_task(
                    user_request,
                    event_callback=event_cb,
                    stream_callback=stream_delta,
                    stream_reset_callback=stream_reset,
                )
                viz_md = create_complete_visualization(result)
                await safe_send({"type": "result", "data": result, "visualization_report_md": viz_md})
            except Exception as e:
                await safe_send({"type": "error", "error": str(e)})

    except WebSocketDisconnect:
        return


