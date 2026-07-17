import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api.models import ChatRequest, ChatResponse, HealthResponse, IngestResponse
from backend.config import VECTOR_STORE_DIR
from backend.ingest.service import run_ingestion
from backend.services import get_rag_pipeline
from backend.vectorstore.store import VectorStore

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_rag_pipeline.cache_clear()
    yield
    get_rag_pipeline.cache_clear()


app = FastAPI(
    title="RAG Chatbot API",
    description="Document Q&A powered by ChromaDB + Groq",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Frontend not found. API is running at /docs"}
    return FileResponse(index_path)


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    try:
        vector_store = VectorStore(persist_directory=str(VECTOR_STORE_DIR))
        count = vector_store.count()
    except Exception:
        count = 0

    return HealthResponse(
        status="ok",
        vector_store_count=count,
        groq_configured=bool(os.getenv("GROQ_API_KEY")),
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        pipeline = get_rag_pipeline()
        history = [msg.model_dump() for msg in request.history]
        result = pipeline.query(
            request.message,
            top_k=request.top_k,
            history=history,
        )
        return ChatResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}") from e


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_documents():
    try:
        result = run_ingestion()
        get_rag_pipeline.cache_clear()
        return IngestResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}") from e
