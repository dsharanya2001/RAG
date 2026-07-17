import os
from typing import Any, Dict, List

from langchain_groq import ChatGroq

from backend.config import (
    DEFAULT_TOP_K,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    SCORE_THRESHOLD,
)
from backend.embeddings.manager import EmbeddingManager
from backend.retriever.retriever import RAGRetriever
from backend.vectorstore.store import VectorStore

SYSTEM_PROMPT = """You are a helpful document assistant. You answer using ONLY the retrieved context from PDF documents.

Important rules:
1. The user may ask a question OR mention topics they want explained (even as a statement). Always explain what the documents say about those topics.
2. Your answer MUST come from the "Retrieved context" section below — it is the primary source of truth.
3. Ignore prior assistant messages that said information was missing. Always re-check the retrieved context fresh.
4. If the retrieved context mentions the topic (even partially), provide a helpful answer with the details found. List each topic the user mentioned if possible.
5. Only say information was not found if the retrieved context truly has zero relevant content for the topic.
6. Do not invent facts not supported by the retrieved context.
"""


class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_manager: EmbeddingManager,
    ):
        self.retriever = RAGRetriever(vector_store, embedding_manager)
        self.llm = self._create_llm()

    def _create_llm(self) -> ChatGroq:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in environment variables")

        return ChatGroq(
            api_key=api_key,
            model=GROQ_MODEL,
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
        )

    def _prepare_retrieval_query(self, question: str) -> str:
        """Use only the current message for retrieval — same as the notebook."""
        text = question.strip()
        if not text:
            return text

        # Statements like "The handbook talks about X, Y, Z" → search for those topics
        lower = text.lower()
        if not text.endswith("?") and (
            lower.startswith("the employee handbook")
            or lower.startswith("the handbook")
            or "talks about" in lower
            or "includes" in lower
            or "covers" in lower
        ):
            return f"employee handbook policies {text}"

        return text

    def _format_history(self, history: List[Dict[str, str]], max_messages: int = 4) -> str:
        if not history:
            return "No prior messages."

        lines = []
        for msg in history[-max_messages:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "")
            if len(content) > 400:
                content = content[:400] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float | None = SCORE_THRESHOLD,
        history: List[Dict[str, str]] | None = None,
    ) -> Dict[str, Any]:
        history = history or []
        retrieval_query = self._prepare_retrieval_query(question)

        results = self.retriever.retrieve(
            retrieval_query,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        if not results:
            return {
                "answer": (
                    "I couldn't find relevant information in the documents for that question. "
                    "Try rephrasing or ask about topics covered in your PDF files."
                ),
                "sources": [],
            }

        # Deduplicate chunks so context window isn't wasted on repeats
        seen_content: set[str] = set()
        unique_results = []
        for doc in results:
            key = doc["content"][:200]
            if key not in seen_content:
                seen_content.add(key)
                unique_results.append(doc)

        context = "\n\n---\n\n".join(doc["content"] for doc in unique_results)
        conversation = self._format_history(history)

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Conversation so far (for context only):\n{conversation}\n\n"
            f"Retrieved context (USE THIS as your primary source):\n{context}\n\n"
            f"User message: {question}\n\n"
            f"Provide a helpful answer based on the retrieved context:"
        )

        response = self.llm.invoke(prompt)

        sources = [
            {
                "source_file": doc["metadata"].get("source_file", "Unknown"),
                "page": doc["metadata"].get("page", doc["metadata"].get("page_number")),
                "similarity_score": doc["similarity_score"],
                "excerpt": doc["content"][:300] + ("..." if len(doc["content"]) > 300 else ""),
            }
            for doc in unique_results
        ]

        return {"answer": response.content, "sources": sources}
