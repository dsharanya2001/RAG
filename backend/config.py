from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "text_file" / "pdf"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_documents"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_TEMPERATURE = 0.1
GROQ_MAX_TOKENS = 2048

DEFAULT_TOP_K = 8
# L2 distances from Chroma are typically > 1; do not filter them with 1 - distance.
SCORE_THRESHOLD = None
