"""
Search tool for web search capabilities.
"""

from typing import Dict, Any, Optional
import httpx
from datetime import datetime

from .base import BaseTool, ToolParameter
from ..utils import settings, get_logger

logger = get_logger(__name__)

_UNSET = object()


class SearchTool(BaseTool):
    """Tool for performing web searches."""
    
    def __init__(self, api_key: Optional[str] | object = _UNSET):
        """
        Initialize search tool.
        
        Args:
            api_key: SerpAPI key (optional)
        """
        # If api_key is omitted, fall back to settings.
        # If api_key is explicitly None, force mock behavior.
        self.api_key = settings.serpapi_key if api_key is _UNSET else api_key
    
    @property
    def name(self) -> str:
        return "web_search"
    
    @property
    def description(self) -> str:
        return (
            "Search the web for current information on a topic. "
            "Returns relevant search results with titles, snippets, and URLs."
        )
    
    @property
    def parameters(self) -> Dict[str, ToolParameter]:
        return {
            "query": ToolParameter(
                type="string",
                description="Search query",
                required=True
            ),
            "num_results": ToolParameter(
                type="number",
                description="Number of results to return (1-10)",
                required=False
            )
        }
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute web search.
        
        Args:
            query: Search query
            num_results: Number of results (default: 5)
        
        Returns:
            Search results
        """
        query = kwargs.get("query")
        num_results = kwargs.get("num_results", 5)
        
        # Fallback if API key not configured
        if not self.api_key:
            logger.warning("SerpAPI key not configured, returning mock results")
            return self._get_mock_results(query, num_results)
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://serpapi.com/search",
                    params={
                        "q": query,
                        "api_key": self.api_key,
                        "num": num_results
                    },
                    timeout=15.0
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return self._format_search_results(data)
                else:
                    logger.error(f"SerpAPI error: {response.status_code}")
                    return {
                        "success": False,
                        "error": f"API error: {response.status_code}"
                    }
        
        except Exception as e:
            logger.error(f"Search tool execution error: {e}")
            return self._get_mock_results(query, num_results)
    
    def _format_search_results(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Format SerpAPI response."""
        results = []
        
        for item in data.get("organic_results", [])[:5]:
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("link", "")
            })
        
        return {
            "success": True,
            "query": data.get("search_parameters", {}).get("q", ""),
            "results": results,
            "total_results": len(results),
            "source": "SerpAPI"
        }
    
    def _get_mock_results(self, query: str, num_results: int) -> Dict[str, Any]:
        """Return mock search results."""
        mock_results = [
            {
                "title": f"Result {i+1} for: {query}",
                "snippet": f"This is a mock search result snippet for query: {query}. Configure SERPAPI_KEY for real results.",
                "url": f"https://example.com/result-{i+1}"
            }
            for i in range(min(num_results, 3))
        ]
        
        return {
            "success": True,
            "query": query,
            "results": mock_results,
            "total_results": len(mock_results),
            "source": "Mock Data (configure SERPAPI_KEY for real data)"
        }

