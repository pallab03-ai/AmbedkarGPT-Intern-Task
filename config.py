"""
config.py
Configuration constants for the AmbedkarGPT RAG-based Q&A system.
Includes type hints, comments, and validation for each parameter.
"""

from typing import Final

# Path to Dr. Ambedkar's speech text file
TEXT_FILE_PATH: Final[str] = "speech.txt"

# Number of characters per text chunk (must be > 0)
CHUNK_SIZE: Final[int] = 300
if CHUNK_SIZE <= 0:
	raise ValueError("CHUNK_SIZE must be greater than 0.")

# Overlap between consecutive chunks (must be >= 0)
CHUNK_OVERLAP: Final[int] = 50
if CHUNK_OVERLAP < 0:
	raise ValueError("CHUNK_OVERLAP must be non-negative.")

# Embedding model to use for vectorization
EMBEDDING_MODEL: Final[str] = "sentence-transformers/all-MiniLM-L6-v2"

# LLM model name for answer generation
LLM_MODEL: Final[str] = "mistral"

# Temperature for LLM sampling (0.0 = deterministic, 1.0 = more random)
LLM_TEMPERATURE: Final[float] = 0.7
if not (0.0 <= LLM_TEMPERATURE <= 1.0):
	raise ValueError("LLM_TEMPERATURE must be between 0.0 and 1.0.")

# Path to ChromaDB vector store directory
VECTOR_STORE_PATH: Final[str] = "./chroma_db"

# Name of the collection in the vector store
COLLECTION_NAME: Final[str] = "ambedkar_speech"

# Number of top results to retrieve from vector store (must be > 0)
TOP_K_RESULTS: Final[int] = 3
if TOP_K_RESULTS <= 0:
	raise ValueError("TOP_K_RESULTS must be greater than 0.")

# Maximum number of tokens in LLM response (must be > 0)
MAX_RESPONSE_TOKENS: Final[int] = 500
if MAX_RESPONSE_TOKENS <= 0:
	raise ValueError("MAX_RESPONSE_TOKENS must be greater than 0.")
