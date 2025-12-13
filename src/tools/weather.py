"""
Weather tool for querying weather information.
"""

from typing import Dict, Any, Optional
import httpx
from datetime import datetime

from .base import BaseTool, ToolParameter
from ..utils import settings, get_logger

logger = get_logger(__name__)

_UNSET = object()


class WeatherTool(BaseTool):
    """Tool for querying weather information using OpenWeatherMap API."""
    
    def __init__(self, api_key: Optional[str] | object = _UNSET):
        """
        Initialize weather tool.
        
        Args:
            api_key: OpenWeatherMap API key (defaults to settings)
        """
        # If api_key is omitted, fall back to settings.
        # If api_key is explicitly None, force mock behavior.
        self.api_key = settings.openweather_api_key if api_key is _UNSET else api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"
    
    @property
    def name(self) -> str:
        return "get_weather"
    
    @property
    def description(self) -> str:
        return (
            "Get current weather information for a specified location. "
            "Returns temperature, conditions, humidity, and wind speed."
        )
    
    @property
    def parameters(self) -> Dict[str, ToolParameter]:
        return {
            "location": ToolParameter(
                type="string",
                description="City name (e.g., 'New York' or 'London,UK')",
                required=True
            ),
            "units": ToolParameter(
                type="string",
                description="Temperature units",
                required=False,
                enum=["metric", "imperial", "standard"]
            )
        }
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute weather query.
        
        Args:
            location: City name
            units: Temperature units (default: metric)
        
        Returns:
            Weather information dictionary
        """
        location = kwargs.get("location")
        units = kwargs.get("units", "metric")
        
        # Fallback if API key not configured
        if not self.api_key:
            logger.warning("OpenWeatherMap API key not configured, returning mock data")
            return self._get_mock_weather(location, units)
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.base_url}/weather",
                    params={
                        "q": location,
                        "appid": self.api_key,
                        "units": units
                    },
                    timeout=10.0
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return self._format_weather_response(data, units)
                else:
                    logger.error(f"Weather API error: {response.status_code}")
                    return {
                        "success": False,
                        "error": f"API error: {response.status_code}"
                    }
        
        except Exception as e:
            logger.error(f"Weather tool execution error: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _format_weather_response(
        self,
        data: Dict[str, Any],
        units: str
    ) -> Dict[str, Any]:
        """Format the API response."""
        temp_unit = {
            "metric": "°C",
            "imperial": "°F",
            "standard": "K"
        }.get(units, "°C")
        
        return {
            "success": True,
            "location": data["name"],
            "country": data["sys"]["country"],
            "temperature": {
                "current": data["main"]["temp"],
                "feels_like": data["main"]["feels_like"],
                "min": data["main"]["temp_min"],
                "max": data["main"]["temp_max"],
                "unit": temp_unit
            },
            "conditions": {
                "main": data["weather"][0]["main"],
                "description": data["weather"][0]["description"]
            },
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"],
            "timestamp": datetime.fromtimestamp(data["dt"]).isoformat(),
            "source": "OpenWeatherMap"
        }
    
    def _get_mock_weather(self, location: str, units: str) -> Dict[str, Any]:
        """Return mock weather data when API key is not available."""
        temp_unit = {
            "metric": "°C",
            "imperial": "°F",
            "standard": "K"
        }.get(units, "°C")
        
        base_temp = 20 if units == "metric" else 68 if units == "imperial" else 293
        
        return {
            "success": True,
            "location": location,
            "country": "MOCK",
            "temperature": {
                "current": base_temp,
                "feels_like": base_temp - 2,
                "min": base_temp - 5,
                "max": base_temp + 5,
                "unit": temp_unit
            },
            "conditions": {
                "main": "Clear",
                "description": "clear sky"
            },
            "humidity": 65,
            "wind_speed": 3.5,
            "timestamp": datetime.now().isoformat(),
            "source": "Mock Data (configure OPENWEATHER_API_KEY for real data)"
        }

