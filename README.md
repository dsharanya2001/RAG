# RAG Document Chatbot

A modular RAG (Retrieval-Augmented Generation) application that lets you chat with your PDF documents. Built with ChromaDB, Sentence Transformers, Groq LLM, FastAPI, and a modern web UI.

## Project Structure

```
RAG/
├── backend/
│   ├── config.py              # Central configuration
│   ├── ingest/                # PDF loading & chunking
│   ├── embeddings/            # Sentence transformer embeddings
│   ├── vectorstore/           # ChromaDB persistence
│   ├── retriever/             # Similarity search
│   ├── rag/                   # LLM pipeline
│   └── api/                   # FastAPI REST endpoints
├── frontend/                  # Chat UI (HTML/CSS/JS)
├── scripts/ingest.py          # CLI ingestion script
├── data/
│   ├── text_file/pdf/         # Place your PDFs here
│   └── vector_store/          # ChromaDB storage (auto-created)
├── notebook/                  # Original Jupyter notebooks
└── run.py                     # Start the server
```

## Setup

1. **Create virtual environment** (if not already done):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

2. **Configure API key**:
   ```bash
   copy .env.example .env
   ```
   Add your Groq API key to `.env`:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Get a free key at [console.groq.com](https://console.groq.com).

3. **Add PDF documents**:
   Place PDF files in `data/text_file/pdf/`.

4. **Ingest documents**:
   ```bash
   python scripts/ingest.py
   ```

5. **Start the server**:
   ```bash
   python run.py
   ```

6. **Open the chatbot** at [http://localhost:8000](http://localhost:8000)

## API Endpoints

| Method | Endpoint       | Description                    |
|--------|----------------|--------------------------------|
| GET    | `/`            | Chat UI                        |
| GET    | `/api/health`  | Server & vector store status   |
| POST   | `/api/chat`    | Ask a question                 |
| POST   | `/api/ingest`  | Re-ingest PDFs                 |
| GET    | `/docs`        | Swagger API documentation      |

### Chat example

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the dress code?", "top_k": 5}'
```

## Configuration

Edit `backend/config.py` to change:

- Embedding model (`all-MiniLM-L6-v2`)
- Chunk size / overlap
- Groq model (`llama-3.1-8b-instant`)
- Retrieval top-k and score threshold
