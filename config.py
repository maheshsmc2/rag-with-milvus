import os
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
USE_RERANK = os.getenv("USE_RERANK", "true").lower() in {"1","true","yes","y"}
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
MILVUS_URI = os.getenv("MILVUS_URI", None)
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", None)
MILVUS_DB_FILE = os.getenv("MILVUS_DB_FILE", "milvus.db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_chunks_v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
