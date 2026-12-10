"""
Central configuration for the RAG Knowledge Assistant.
Local-first prototype settings; adjust after evaluation.
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Embeddings: use this same model/version for chunks and user queries.
EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIMENSIONS = 384

# Chunking defaults. Format-aware logic should preserve complete table rows,
# short policy rules, and slides even when they are smaller than this target.
CHUNK_TARGET_TOKENS = 380
CHUNK_MAX_TOKENS = 380
CHUNK_OVERLAP_TOKENS = 60

# Persistent local Qdrant
QDRANT_PATH = Path(os.getenv("RAG_QDRANT_PATH", str(PROJECT_ROOT / "storage" / "qdrant")))
QDRANT_COLLECTION_NAME = os.getenv("RAG_QDRANT_COLLECTION", "rag_knowledge_assistant")
QDRANT_DISTANCE = "Cosine"

# Retrieval
RETRIEVAL_TOP_K = 5
RETRIEVAL_MIN_SCORE = 0.65
# Keep the unchanged baseline as default while the hybrid experiment is reviewed.
RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "semantic")
HYBRID_CANDIDATES = 50
HYBRID_RRF_CONSTANT = 10
HYBRID_LEXICAL_WEIGHT = 1.0
HYBRID_MIN_SCORE = 0.65
REFINED_ADMISSION = 'balanced'
REFINED_SELECTION = 'compact'

# Local answer-generation model through Ollama. Pull the model separately first.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "qwen3:8b")
LLM_TEMPERATURE = 0.1
LLM_NUM_CTX = 8192
LLM_MAX_TOKENS = 512

# Exact-match response cache
CACHE_ENABLED = True
CACHE_TTL_SECONDS = 10 * 60  # Initial value to evaluate: 5–15 minutes.
CACHE_DB_PATH = PROJECT_ROOT / "storage" / "response_cache.sqlite3"

# Increment when prompts or indexing conventions change.
PROMPT_VERSION = "v10"
INDEX_VERSION = "v2"

INCLUDE_SOURCE_CITATIONS = True
ABSTAIN_WHEN_EVIDENCE_INSUFFICIENT = True

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv", ".html", ".htm", ".pptx"}

# Create local storage directories; this does not download models or ingest files.
QDRANT_PATH.parent.mkdir(parents=True, exist_ok=True)
CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

