from backend.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    PDF_DIR,
    VECTOR_STORE_DIR,
)
from backend.embeddings.manager import EmbeddingManager
from backend.ingest.pdf_loader import process_all_pdfs
from backend.ingest.splitter import split_documents
from backend.vectorstore.store import VectorStore


def run_ingestion(
    pdf_directory: str | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict:
    """Load PDFs, chunk, embed, and store in ChromaDB."""
    pdf_dir = pdf_directory or str(PDF_DIR)

    documents = process_all_pdfs(pdf_dir)
    if not documents:
        return {
            "status": "warning",
            "message": f"No PDF documents found in {pdf_dir}",
            "documents_loaded": 0,
            "chunks_stored": 0,
        }

    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = [doc.page_content for doc in chunks]

    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL)
    embeddings = embedding_manager.generate_embeddings(texts)

    vector_store = VectorStore(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_STORE_DIR),
    )
    vector_store.add_documents(chunks, embeddings)

    return {
        "status": "success",
        "message": "Ingestion completed successfully",
        "documents_loaded": len(documents),
        "chunks_stored": len(chunks),
        "vector_store_count": vector_store.count(),
    }
