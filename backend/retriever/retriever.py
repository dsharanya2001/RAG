from typing import Any, Dict, List

from backend.embeddings.manager import EmbeddingManager
from backend.vectorstore.store import VectorStore


def distance_to_similarity(distance: float) -> float:
    """Convert Chroma L2 distance to a 0-1 similarity score for display."""
    return round(1 / (1 + distance), 4)


class RAGRetriever:
    """Query-based retrieval from the vector store."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        score_threshold: float | None = None,
    ) -> List[Dict[str, Any]]:
        print(f"Retrieving documents for query: '{query}'")

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
            )
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

        retrieved_docs: List[Dict[str, Any]] = []

        if not results["documents"] or not results["documents"][0]:
            print("No documents found")
            return retrieved_docs

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]

        for i, (doc_id, document, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances)
        ):
            similarity_score = distance_to_similarity(distance)
            if score_threshold is not None and similarity_score < score_threshold:
                continue

            retrieved_docs.append(
                {
                    "id": doc_id,
                    "content": document,
                    "metadata": metadata,
                    "similarity_score": similarity_score,
                    "distance": distance,
                    "rank": i + 1,
                }
            )

        print(f"Retrieved {len(retrieved_docs)} documents")
        return retrieved_docs
