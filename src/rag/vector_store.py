"""
Vector store for RAG functionality using ChromaDB.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from ..utils import get_logger, settings

logger = get_logger(__name__)


class VectorStore:
    """Vector store for document storage and retrieval."""
    
    def __init__(
        self,
        collection_name: str = "default",
        persist_directory: Optional[Path] = None
    ):
        """
        Initialize vector store.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist data
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.get_chroma_path()

        # Embedding function (local, no external API required)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.Client(
            ChromaSettings(
                persist_directory=str(self.persist_directory),
                anonymized_telemetry=False
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"description": "Multi-agent task planner knowledge base"}
        )
        
        logger.info(f"Initialized vector store: {collection_name}")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document texts
            metadatas: Optional list of metadata dicts
            ids: Optional list of document IDs
        """
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        
        if metadatas is None:
            metadatas = [{"source": "unknown"} for _ in documents]
        
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} documents to {self.collection_name}")
    
    def query(
        self,
        query_text: str,
        n_results: int = 5
    ) -> Dict[str, Any]:
        """
        Query the vector store.
        
        Args:
            query_text: Query text
            n_results: Number of results to return
        
        Returns:
            Query results with documents and metadata
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        # Format results
        formatted_results = {
            "query": query_text,
            "documents": [],
            "metadatas": [],
            "distances": []
        }
        
        if results and results["documents"] and len(results["documents"]) > 0:
            formatted_results["documents"] = results["documents"][0]
            formatted_results["metadatas"] = results["metadatas"][0] if results["metadatas"] else []
            formatted_results["distances"] = results["distances"][0] if results["distances"] else []
        
        logger.debug(f"Query returned {len(formatted_results['documents'])} results")
        
        return formatted_results
    
    def delete_collection(self) -> None:
        """Delete the current collection."""
        self.client.delete_collection(self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")
    
    def get_collection_count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()
    
    def load_documents_from_directory(
        self,
        directory: Path,
        file_pattern: str = "*.txt"
    ) -> int:
        """
        Load documents from a directory.
        
        Args:
            directory: Directory path
            file_pattern: File pattern to match
        
        Returns:
            Number of documents loaded
        """
        documents = []
        metadatas = []
        ids = []
        
        for file_path in directory.glob(file_pattern):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append(content)
                    metadatas.append({
                        "source": str(file_path),
                        "filename": file_path.name
                    })
                    ids.append(f"file_{file_path.stem}")
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
        
        if documents:
            self.add_documents(documents, metadatas, ids)
        
        logger.info(f"Loaded {len(documents)} documents from {directory}")
        return len(documents)


# Example usage function
def create_sample_knowledge_base() -> VectorStore:
    """Create a sample knowledge base with travel information."""
    vector_store = VectorStore(collection_name="travel_knowledge")
    
    # Sample documents
    sample_docs = [
        "New York City is known for its iconic landmarks including the Statue of Liberty, Times Square, and Central Park. The best time to visit is during spring (April-May) or fall (September-November).",
        "San Francisco is famous for the Golden Gate Bridge, Alcatraz Island, and its cable cars. The city has a Mediterranean climate with cool summers and mild winters.",
        "Tokyo is a vibrant metropolis combining modern technology with traditional culture. Major attractions include Senso-ji Temple, Tokyo Skytree, and Shibuya Crossing.",
        "London offers world-class museums like the British Museum and Natural History Museum, most of which are free. The city has excellent public transportation via the Underground (Tube).",
        "Paris is renowned for the Eiffel Tower, Louvre Museum, and Notre-Dame Cathedral. French cuisine and café culture are integral to the Parisian experience."
    ]
    
    metadatas = [
        {"city": "New York", "country": "USA", "topic": "travel"},
        {"city": "San Francisco", "country": "USA", "topic": "travel"},
        {"city": "Tokyo", "country": "Japan", "topic": "travel"},
        {"city": "London", "country": "UK", "topic": "travel"},
        {"city": "Paris", "country": "France", "topic": "travel"}
    ]
    
    vector_store.add_documents(sample_docs, metadatas)
    
    return vector_store

