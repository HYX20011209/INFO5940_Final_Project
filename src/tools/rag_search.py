"""
RAG search tool backed by ChromaDB vector store.
"""

from typing import Dict, Any, Optional, List
from pathlib import Path

from .base import BaseTool, ToolParameter
from ..rag.vector_store import VectorStore
from ..utils import settings, get_logger

logger = get_logger(__name__)


class RAGSearchTool(BaseTool):
    """Tool for searching the local knowledge base using vector similarity."""

    def __init__(self, collection_name: str = "knowledge_base", persist_dir: Optional[Path] = None):
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self._vs: Optional[VectorStore] = None

    @property
    def name(self) -> str:
        return "rag_search"

    @property
    def description(self) -> str:
        return (
            "Search the local knowledge base (RAG) for relevant information. "
            "Returns top matching document snippets with metadata."
        )

    @property
    def parameters(self) -> Dict[str, ToolParameter]:
        return {
            "query": ToolParameter(
                type="string",
                description="Search query",
                required=True,
            ),
            "n_results": ToolParameter(
                type="number",
                description="Number of results to return (1-10)",
                required=False,
            ),
        }

    def _get_vector_store(self) -> VectorStore:
        if not self._vs:
            self._vs = VectorStore(collection_name=self.collection_name, persist_directory=self.persist_dir)
        return self._vs

    def _ensure_loaded(self, vs: VectorStore) -> Dict[str, Any]:
        """Lazy-load documents from data/knowledge_base if the collection is empty."""
        try:
            count = vs.get_collection_count()
            if count > 0:
                return {"loaded": False, "count": count}

            kb_dir = settings.knowledge_base_dir
            loaded = 0
            if kb_dir.exists():
                loaded += vs.load_documents_from_directory(kb_dir, "*.txt")
                loaded += vs.load_documents_from_directory(kb_dir, "*.md")
            return {"loaded": True, "count": vs.get_collection_count(), "kb_dir": str(kb_dir), "loaded_files": loaded}
        except Exception as e:
            logger.warning(f"Failed to ensure knowledge base loaded: {e}")
            return {"loaded": False, "error": str(e)}

    async def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query")
        n_results = int(kwargs.get("n_results", 5))
        n_results = max(1, min(10, n_results))

        try:
            vs = self._get_vector_store()
            load_info = self._ensure_loaded(vs)
            raw = vs.query(query_text=query, n_results=n_results)

            results: List[Dict[str, Any]] = []
            docs = raw.get("documents", []) or []
            metas = raw.get("metadatas", []) or []
            dists = raw.get("distances", []) or []

            for i, doc in enumerate(docs):
                meta = metas[i] if i < len(metas) else {}
                dist = dists[i] if i < len(dists) else None
                snippet = (doc[:400] + "...") if isinstance(doc, str) and len(doc) > 400 else doc
                results.append(
                    {
                        "rank": i + 1,
                        "snippet": snippet,
                        "metadata": meta,
                        "distance": dist,
                    }
                )

            return {
                "success": True,
                "query": query,
                "results": results,
                "total_results": len(results),
                "load_info": load_info,
                "source": "RAG (ChromaDB + SentenceTransformers)",
            }

        except Exception as e:
            logger.error(f"RAG search tool execution error: {e}")
            return {"success": False, "error": str(e)}


