import os, tempfile
from typing import List
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from config import (
    EMBEDDING_MODEL, RERANK_MODEL, USE_RERANK,
    CHUNK_SIZE, CHUNK_OVERLAP,
    MILVUS_URI, MILVUS_TOKEN, MILVUS_DB_FILE, COLLECTION_NAME,
    OPENAI_API_KEY, OPENAI_MODEL, TEMPERATURE, MAX_TOKENS,
)
from rag_utils import (
    read_docs, build_corpus, to_metadatas, embed_chunks, embed_query,
    Embedder, Reranker, Chunk
)
from milvus_io import MilvusIO, MilvusConf

load_dotenv()
st.set_page_config(page_title="RAG with Milvus (Lite)", page_icon="🧠", layout="wide")

st.sidebar.title("📥 Ingest Documents")
uploaded_files = st.sidebar.file_uploader("Upload PDFs or .txt", type=["pdf","txt"], accept_multiple_files=True)
use_rerank = st.sidebar.checkbox("Use Reranker (CrossEncoder)", value=USE_RERANK)
top_k = st.sidebar.slider("Top-K retrieve", 3, 15, 8)
if st.sidebar.button("Clear Index"):
    st.session_state["reset_index"] = True
else:
    st.session_state["reset_index"] = False

st.title("🧠 RAG with Milvus (Lite) — Project 23")

tempdir = tempfile.mkdtemp(prefix="rag_uploads_")
paths = []
if uploaded_files:
    for uf in uploaded_files:
        p = os.path.join(tempdir, uf.name)
        with open(p, "wb") as f:
            f.write(uf.read())
        paths.append(p)

if "embedder" not in st.session_state:
    st.session_state["embedder"] = Embedder(EMBEDDING_MODEL)
if "reranker" not in st.session_state and use_rerank:
    st.session_state["reranker"] = Reranker(RERANK_MODEL)

milvus_conf = MilvusConf(uri=MILVUS_URI, token=MILVUS_TOKEN, db_file=MILVUS_DB_FILE, collection_name=COLLECTION_NAME)
milvus = MilvusIO(conf=milvus_conf, dim=st.session_state["embedder"].dim)
if st.session_state.get("reset_index"):
    milvus.clear()
    st.success("Index cleared.")

if st.sidebar.button("Ingest"):
    if not paths:
        st.warning("Please upload files first.")
    else:
        with st.spinner("Reading documents..."):
            docs = read_docs(paths)
        with st.spinner("Chunking documents..."):
            chunks = build_corpus(docs, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            st.session_state["chunks"] = chunks
        with st.spinner("Embedding..."):
            embs = embed_chunks(st.session_state["embedder"], chunks)
        with st.spinner("Writing to Milvus..."):
            metas = to_metadatas(chunks)
            milvus.insert(embeddings=embs, metadatas=metas)
        st.success(f"Ingested {len(chunks)} chunks into Milvus.")

query = st.text_input("Ask a question about your documents")
go = st.button("Answer")

def synthesize_answer(query: str, contexts: List[Chunk]) -> str:
    if not OPENAI_API_KEY:
        return "⚠ No OPENAI_API_KEY set. Provide one in .env or HF Space secrets."
    client = OpenAI(api_key=OPENAI_API_KEY)
    context_block = "\n\n".join([f"[{i+1}] Source: {os.path.basename(c.source)} (chunk {c.chunk_id})\n{c.text}" for i,c in enumerate(contexts)])
    sys = "You are a precise assistant. Answer ONLY using the provided context snippets. Cite sources like [1], [2]. If unsure, say you don't know."
    user = f"Question: {query}\n\nContext:\n{context_block}"
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role":"system","content":sys},{"role":"user","content":user}],
        temperature=float(TEMPERATURE),
        max_tokens=int(MAX_TOKENS)
    )
    return resp.choices[0].message.content

if go and query.strip():
    qvec = embed_query(st.session_state["embedder"], query)
    hits_list = milvus.search(qvec, k=top_k)
    hits = hits_list[0] if hits_list else []
    candidates = [Chunk(text=h.get("text",""), source=h.get("source",""), chunk_id=int(h.get("chunk_id",-1)), start=int(h.get("start",0)), end=int(h.get("end",0))) for h in hits]

    if use_rerank and "reranker" in st.session_state and candidates:
        candidates = st.session_state["reranker"].rerank(query, candidates, top_k=min(5, len(candidates)))

    with st.spinner("Generating answer..."):
        answer = synthesize_answer(query, candidates)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    for i, c in enumerate(candidates, start=1):
        with st.expander(f"[{i}] {os.path.basename(c.source)} — chunk {c.chunk_id} ({c.start}-{c.end})"):
            st.write(c.text)
