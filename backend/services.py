from functools import lru_cache

from backend.config import COLLECTION_NAME, EMBEDDING_MODEL, VECTOR_STORE_DIR
from backend.embeddings.manager import EmbeddingManager
from backend.rag.pipeline import RAGPipeline
from backend.vectorstore.store import VectorStore


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL)
    vector_store = VectorStore(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_STORE_DIR),
    )
    return RAGPipeline(vector_store, embedding_manager)
