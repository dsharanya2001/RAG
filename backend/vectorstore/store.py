import os
import uuid
from typing import Any, List

import chromadb
import numpy as np


class VectorStore:
    def __init__(
        self,
        collection_name: str = "pdf_documents",
        persist_directory: str | os.PathLike = "data/vector_store",
    ):
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self) -> None:
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "PDF document embeddings for RAG"},
        )
        print(
            f"Vector store ready: {self.collection_name} "
            f"({self.collection.count()} documents)"
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        print(f"Adding {len(documents)} documents to vector store")

        ids = []
        metadatas = []
        documents_text = []
        embedding_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)
            documents_text.append(doc.page_content)
            embedding_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            embeddings=embedding_list,
            metadatas=metadatas,
            documents=documents_text,
        )
        print(f"Successfully added {len(documents)} documents")

    def count(self) -> int:
        return self.collection.count()
