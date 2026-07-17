# RAG Chatbot — Application Architecture Guide

This document explains how the RAG (Retrieval-Augmented Generation) chatbot application was built: how the Jupyter notebook code was modularized, how the frontend and backend work, and how they connect.

---

## 1. Overview

The application lets users chat with PDF documents (e.g. an employee handbook). When a user asks a question:

1. The **frontend** sends the question to the **backend API**
2. The backend **searches** stored document chunks in ChromaDB
3. Relevant chunks are passed as **context** to the **Groq LLM**
4. The LLM generates an answer based only on that context
5. The answer is sent back to the frontend and displayed in the chat UI

```
┌─────────────┐     HTTP (JSON)      ┌──────────────────────────────────────┐
│   Frontend  │ ◄──────────────────► │           FastAPI Backend            │
│  (Browser)  │                      │                                      │
│             │                      │  ┌─────────┐   ┌─────────────────┐  │
│ index.html  │                      │  │   API   │──►│  RAG Pipeline   │  │
│  app.js     │                      │  │ /chat   │   │                 │  │
│ styles.css  │                      │  └─────────┘   │  Retriever ──►  │  │
└─────────────┘                      │                │  ChromaDB       │  │
                                     │                │       │         │  │
                                     │                │       ▼         │  │
                                     │                │  Groq LLM       │  │
                                     │                └─────────────────┘  │
                                     └──────────────────────────────────────┘
```

---

## 2. From Notebook to Modular Backend

The original logic lived in `notebook/pdf_loader.ipynb` as a single linear script. It was split into focused Python modules under `backend/`:

| Notebook concept | Module | File |
|------------------|--------|------|
| Load PDFs | Ingest | `backend/ingest/pdf_loader.py` |
| Split into chunks | Ingest | `backend/ingest/splitter.py` |
| Run full ingestion | Ingest | `backend/ingest/service.py` |
| Sentence embeddings | Embeddings | `backend/embeddings/manager.py` |
| ChromaDB storage | Vector store | `backend/vectorstore/store.py` |
| Similarity search | Retriever | `backend/retriever/retriever.py` |
| Context + LLM answer | RAG | `backend/rag/pipeline.py` |
| REST API | API | `backend/api/main.py` |
| Settings | Config | `backend/config.py` |

### Why modular?

- Each piece has one job (load PDFs, embed, retrieve, generate)
- The API can call the RAG pipeline without running notebook cells
- Easier to test, change, and extend (e.g. swap LLM or vector DB)

---

## 3. Backend Architecture

### 3.1 Entry point — `run.py`

```python
uvicorn.run("backend.api.main:app", host="0.0.0.0", port=8000, reload=True)
```

This starts the **Uvicorn** web server, which runs the **FastAPI** application defined in `backend/api/main.py` on port **8000**.

### 3.2 Configuration — `backend/config.py`

Central settings used across the app:

- `PDF_DIR` — where PDF files live (`data/text_file/pdf/`)
- `VECTOR_STORE_DIR` — ChromaDB storage (`data/vector_store/`)
- `EMBEDDING_MODEL` — `all-MiniLM-L6-v2` (Sentence Transformers)
- `GROQ_MODEL` — `llama-3.1-8b-instant`
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — text splitting parameters

API keys are loaded from `.env` via `python-dotenv` (e.g. `GROQ_API_KEY`).

### 3.3 Data ingestion pipeline

Run once (or when PDFs change) with:

```bash
python scripts/ingest.py
```

**Flow:**

```
PDF files
   │
   ▼
pdf_loader.py      → Load pages with PyPDFLoader
   │
   ▼
splitter.py        → Split into ~1000-char chunks (200 overlap)
   │
   ▼
EmbeddingManager   → Convert each chunk to a 384-dim vector
   │
   ▼
VectorStore        → Save chunks + embeddings in ChromaDB
```

### 3.4 RAG query pipeline

When a user sends a chat message, `backend/rag/pipeline.py` runs:

```
User question
   │
   ▼
_prepare_retrieval_query()   → Normalize question (handle statements vs questions)
   │
   ▼
RAGRetriever.retrieve()      → Embed query, search ChromaDB for top 8 chunks
   │
   ▼
Build prompt                 → System prompt + chat history + retrieved context
   │
   ▼
ChatGroq (LLM)               → Generate answer from context
   │
   ▼
Return { answer, sources }
```

**Key classes:**

- `EmbeddingManager` — loads Sentence Transformers model, creates embeddings
- `VectorStore` — wraps ChromaDB persistent client
- `RAGRetriever` — embeds the query and runs similarity search
- `RAGPipeline` — orchestrates retrieval + LLM generation

### 3.5 Singleton service — `backend/services.py`

```python
@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    ...
```

The embedding model and vector store are **loaded once** and reused for all requests. This avoids reloading the model on every question (which would be slow).

### 3.6 API layer — `backend/api/main.py`

FastAPI exposes these endpoints:

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/` | Serves the chat UI (`frontend/index.html`) |
| `GET` | `/static/*` | Serves CSS and JavaScript files |
| `GET` | `/api/health` | Checks server, document count, API key |
| `POST` | `/api/chat` | Main chat endpoint |
| `POST` | `/api/ingest` | Re-ingest PDFs into vector store |
| `GET` | `/docs` | Auto-generated Swagger API documentation |

**Request/response models** (`backend/api/models.py`) use **Pydantic** for validation:

```python
# Chat request (from frontend)
{
  "message": "What is the dress code?",
  "top_k": 8,
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}

# Chat response (to frontend)
{
  "answer": "According to the handbook...",
  "sources": [ ... ]   // returned by API but not shown in UI
}
```

---

## 4. Frontend Architecture

The frontend is a **vanilla HTML/CSS/JavaScript** chat interface — no React or build step.

### 4.1 Files

| File | Role |
|------|------|
| `frontend/index.html` | Page structure: sidebar, message area, input form |
| `frontend/styles.css` | Dark-themed layout, scrollable messages, fixed input bar |
| `frontend/app.js` | All chat logic: send messages, call API, display replies |

### 4.2 UI layout

```
┌──────────────────┬────────────────────────────────────────┐
│     Sidebar      │  Chat header                           │
│  - Brand         ├────────────────────────────────────────┤
│  - Status        │                                        │
│  - Suggestions   │  Messages (scrollable)                 │
│  - Clear chat    │  - User bubbles (right)                │
│                  │  - AI bubbles (left)                   │
│                  ├────────────────────────────────────────┤
│                  │  Input box + Send button (fixed bottom)  │
└──────────────────┴────────────────────────────────────────┘
```

### 4.3 Frontend logic — `app.js`

**On page load:**
- Calls `GET /api/health` to show "Ready" or warnings in the sidebar

**When user sends a message:**
1. Append user message to the chat UI
2. Show typing indicator
3. `POST /api/chat` with JSON body:

```javascript
fetch("/api/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    message: query,
    top_k: 8,
    history: getHistoryForApi()   // last 6 messages for follow-ups
  })
})
```

4. Display the `answer` from the response
5. Store message pair in `conversationHistory` for follow-up questions

**Conversation memory:** The frontend keeps the last few messages and sends them with each request so follow-ups like "what about men?" work in context.

---

## 5. How Frontend and Backend Connect

### 5.1 Same-origin serving (no separate frontend server)

The backend **serves the frontend directly**. There is no separate React dev server or port 3000.

In `backend/api/main.py`:

```python
# Static files (CSS, JS)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Main page
@app.get("/")
async def serve_frontend():
    return FileResponse("frontend/index.html")
```

When you open **http://localhost:8000**:
- `/` → `index.html`
- `/static/styles.css` → CSS
- `/static/app.js` → JavaScript
- `/api/chat` → backend logic

Because everything is on **the same host and port**, the frontend uses relative URLs:

```javascript
const API_BASE = "";   // empty = same origin (localhost:8000)
fetch("/api/chat", ...)
```

No CORS issues in normal use. CORS middleware is still enabled for flexibility if you later host the frontend elsewhere.

### 5.2 Full request flow (one question)

```
Browser                    FastAPI                     RAG Pipeline
   │                          │                              │
   │  POST /api/chat          │                              │
   │  { message, history }    │                              │
   │ ───────────────────────► │                              │
   │                          │  pipeline.query(message)     │
   │                          │ ────────────────────────────►│
   │                          │                              │ embed query
   │                          │                              │ search ChromaDB
   │                          │                              │ call Groq LLM
   │                          │  { answer, sources }         │
   │                          │ ◄────────────────────────────│
   │  JSON response           │                              │
   │ ◄─────────────────────── │                              │
   │                          │                              │
   │  Render answer in UI     │                              │
```

### 5.3 Technologies involved

| Layer | Technology |
|-------|------------|
| Web server | Uvicorn |
| API framework | FastAPI |
| PDF loading | LangChain + PyPDF |
| Text splitting | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (persistent, local) |
| LLM | Groq API (`llama-3.1-8b-instant`) via LangChain |
| Frontend | HTML, CSS, JavaScript (fetch API) |

---

## 6. Project Folder Structure

```
RAG/
├── run.py                      # Start server
├── requirements.txt            # Python dependencies
├── .env                        # GROQ_API_KEY (not committed)
├── .env.example                # Template for API key
│
├── backend/
│   ├── config.py               # Paths, models, settings
│   ├── services.py             # Cached RAG pipeline instance
│   ├── ingest/
│   │   ├── pdf_loader.py       # Load PDFs from folder
│   │   ├── splitter.py         # Chunk documents
│   │   └── service.py          # Full ingestion orchestration
│   ├── embeddings/
│   │   └── manager.py          # Sentence Transformer wrapper
│   ├── vectorstore/
│   │   └── store.py            # ChromaDB wrapper
│   ├── retriever/
│   │   └── retriever.py        # Similarity search
│   ├── rag/
│   │   └── pipeline.py         # Retrieve + LLM answer
│   └── api/
│       ├── main.py             # FastAPI routes
│       └── models.py           # Request/response schemas
│
├── frontend/
│   ├── index.html              # Chat page
│   ├── styles.css              # UI styling
│   └── app.js                  # Chat logic + API calls
│
├── scripts/
│   └── ingest.py               # CLI to ingest PDFs
│
├── data/
│   ├── text_file/pdf/          # Put PDF files here
│   └── vector_store/           # ChromaDB data (auto-created)
│
└── notebook/
    └── pdf_loader.ipynb        # Original prototype
```

---

## 7. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API key
copy .env.example .env
# Edit .env and add GROQ_API_KEY=...

# 3. Add PDFs to data/text_file/pdf/

# 4. Ingest documents (one time or when PDFs change)
python scripts/ingest.py

# 5. Start the server
python run.py

# 6. Open browser
# http://localhost:8000
```

---

## 8. Extending the Application

| Goal | Where to change |
|------|-----------------|
| Change LLM model | `backend/config.py` → `GROQ_MODEL` |
| Change chunk size | `backend/config.py` → `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| More retrieved chunks | `backend/config.py` → `DEFAULT_TOP_K` |
| Add new API endpoint | `backend/api/main.py` |
| Change chat UI look | `frontend/styles.css` |
| Show/hide sources | `frontend/app.js` → `createMessageElement()` |
| Support new file types | `backend/ingest/pdf_loader.py` |
| Swap vector DB | `backend/vectorstore/store.py` |

---

## 9. Summary

- **Notebook** → logic extracted into reusable Python modules under `backend/`
- **Backend** → FastAPI exposes REST endpoints; RAG pipeline handles search + LLM
- **Frontend** → simple HTML/JS chat UI that calls `/api/chat` via `fetch`
- **Connection** → FastAPI serves both the UI and the API on port 8000; frontend uses relative URLs to the same server

The result is a self-contained document Q&A chatbot: ingest PDFs once, then ask questions through the web interface.
