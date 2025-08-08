from __future__ import annotations
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    start: int
    end: int

def read_docs(paths: List[str]) -> List[Tuple[str, str]]:
    out = []
    for p in paths:
        if p.lower().endswith('.pdf'):
            reader = PdfReader(p)
            text = []
            for page in reader.pages:
                try:
                    text.append(page.extract_text() or "")
                except Exception:
                    text.append("")
            out.append((p, "\n".join(text)))
        else:
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                out.append((p, f.read()))
    return out

def chunk_text(txt: str, size: int = 800, overlap: int = 120):
    tokens = list(txt)
    chunks = []
    i = 0
    while i < len(tokens):
        j = min(i + size, len(tokens))
        chunk = "".join(tokens[i:j]).strip()
        if chunk:
            chunks.append((i, j, chunk))
        i = j - overlap if j - overlap > i else j
    return chunks

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype(np.float32).tolist()

class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Chunk], top_k: int = 5) -> List[Chunk]:
        if not candidates:
            return []
        import numpy as np
        pairs = [[query, c.text] for c in candidates]
        scores = self.model.predict(pairs)
        order = np.argsort(scores)[::-1][:top_k]
        return [candidates[i] for i in order]

def build_corpus(docs, size: int, overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    cid = 0
    for source, text in docs:
        for (s, e, ch) in chunk_text(text, size=size, overlap=overlap):
            chunks.append(Chunk(text=ch, source=source, chunk_id=cid, start=s, end=e))
            cid += 1
    return chunks

def to_metadatas(chunks: List[Chunk]):
    return [{
        "text": c.text,
        "source": c.source,
        "chunk_id": c.chunk_id,
        "start": c.start,
        "end": c.end
    } for c in chunks]

def embed_chunks(embedder: Embedder, chunks: List[Chunk]):
    texts = [c.text for c in chunks]
    return embedder.encode(texts)

def embed_query(embedder: Embedder, q: str):
    return embedder.encode([q])
