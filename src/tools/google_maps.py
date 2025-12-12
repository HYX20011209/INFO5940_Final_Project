"""
Google Maps tool for directions/route planning.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime

import httpx

from .base import BaseTool, ToolParameter
from ..utils import settings, get_logger

logger = get_logger(__name__)


class GoogleMapsDirectionsTool(BaseTool):
    """
    Tool for getting route directions using Google Maps Directions API.

    Notes:
    - Requires GOOGLE_MAPS_API_KEY for real data
    - Falls back to mock data if not configured
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.google_maps_api_key
        self.base_url = "https://maps.googleapis.com/maps/api/directions/json"

    @property
    def name(self) -> str:
        return "get_directions"

    @property
    def description(self) -> str:
        return (
            "Get route directions between two locations using Google Maps. "
            "Returns distance, duration, and step-by-step instructions."
        )

    @property
    def parameters(self) -> Dict[str, ToolParameter]:
        return {
            "origin": ToolParameter(
                type="string",
                description="Starting point (address, landmark, or lat,lng)",
                required=True,
            ),
            "destination": ToolParameter(
                type="string",
                description="Destination (address, landmark, or lat,lng)",
                required=True,
            ),
            "mode": ToolParameter(
                type="string",
                description="Travel mode",
                required=False,
                enum=["driving", "walking", "bicycling", "transit"],
            ),
            "language": ToolParameter(
                type="string",
                description="Language for directions (e.g., 'en' or 'zh-CN')",
                required=False,
            ),
            "alternatives": ToolParameter(
                type="boolean",
                description="Whether to return alternative routes",
                required=False,
            ),
        }

    def validate_parameters(self, **kwargs) -> bool:
        """Stricter validation: required strings must be non-empty."""
        origin = kwargs.get("origin")
        destination = kwargs.get("destination")
        if not (isinstance(origin, str) and origin.strip()):
            return False
        if not (isinstance(destination, str) and destination.strip()):
            return False
        return True

    async def execute(self, **kwargs) -> Dict[str, Any]:
        origin = kwargs.get("origin")
        destination = kwargs.get("destination")
        mode = kwargs.get("mode", "transit")
        language = kwargs.get("language", "en")
        alternatives = bool(kwargs.get("alternatives", False))

        if not self.api_key:
            logger.warning("Google Maps API key not configured, returning mock directions")
            return self._get_mock_directions(origin, destination, mode)

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    self.base_url,
                    params={
                        "origin": origin,
                        "destination": destination,
                        "mode": mode,
                        "language": language,
                        "alternatives": "true" if alternatives else "false",
                        "key": self.api_key,
                    },
                    timeout=15.0,
                )

            if resp.status_code != 200:
                logger.error(f"Google Maps API error: {resp.status_code}")
                return {"success": False, "error": f"API error: {resp.status_code}"}

            data = resp.json()
            status = data.get("status")
            if status != "OK":
                # Common: REQUEST_DENIED, ZERO_RESULTS, OVER_QUERY_LIMIT
                return {
                    "success": False,
                    "error": f"Google Maps Directions status: {status}",
                    "details": data.get("error_message") or data,
                }

            return self._format_directions_response(data)

        except Exception as e:
            logger.error(f"Google Maps directions tool execution error: {e}")
            return {"success": False, "error": str(e)}

    def _format_directions_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        routes = data.get("routes", [])
        if not routes:
            return {"success": False, "error": "No routes returned"}

        route0 = routes[0]
        legs = route0.get("legs", [])
        if not legs:
            return {"success": False, "error": "No legs in route"}

        leg0 = legs[0]
        steps = leg0.get("steps", [])

        formatted_steps: List[Dict[str, Any]] = []
        for s in steps[:25]:
            # Directions API provides HTML instructions; keep both raw and plain-ish
            html_instr = s.get("html_instructions", "")
            formatted_steps.append(
                {
                    "instruction_html": html_instr,
                    "distance": (s.get("distance") or {}).get("text"),
                    "duration": (s.get("duration") or {}).get("text"),
                    "travel_mode": s.get("travel_mode"),
                }
            )

        return {
            "success": True,
            "origin": leg0.get("start_address"),
            "destination": leg0.get("end_address"),
            "distance": (leg0.get("distance") or {}).get("text"),
            "duration": (leg0.get("duration") or {}).get("text"),
            "steps": formatted_steps,
            "polyline": (route0.get("overview_polyline") or {}).get("points"),
            "timestamp": datetime.now().isoformat(),
            "source": "Google Maps Directions API",
        }

    def _get_mock_directions(self, origin: str, destination: str, mode: str) -> Dict[str, Any]:
        return {
            "success": True,
            "origin": origin,
            "destination": destination,
            "distance": "2.5 km",
            "duration": "18 mins",
            "steps": [
                {
                    "instruction_html": f"Start at {origin}",
                    "distance": "0.1 km",
                    "duration": "1 min",
                    "travel_mode": mode,
                },
                {
                    "instruction_html": "Continue towards the destination",
                    "distance": "2.4 km",
                    "duration": "17 mins",
                    "travel_mode": mode,
                },
                {
                    "instruction_html": f"Arrive at {destination}",
                    "distance": None,
                    "duration": None,
                    "travel_mode": mode,
                },
            ],
            "polyline": None,
            "timestamp": datetime.now().isoformat(),
            "source": "Mock Data (configure GOOGLE_MAPS_API_KEY for real data)",
        }


