"""Retrieval over the help-centre corpus: dense (Chroma, cosine), BM25, hybrid (RRF) and cross-encoder re-ranking."""
import json
import re

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60

DOCS = json.load(open("data/help_center.json"))
DOC_IDS = [d["doc_id"] for d in DOCS]
INDEXED = [f"{d['doc_id']}: {d['text']}" for d in DOCS]          # "<doc_id>: <text>" for every retriever
TEXT_BY_ID = {d["doc_id"]: d["text"] for d in DOCS}
_CACHE = {}


def tokenize(text):
    """Split on anything that is not a letter or digit: ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------- embeddings ----------
def _embedder():
    if "embed" not in _CACHE:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(EMBED_MODEL)
            _CACHE["embed"] = ("sbert", model)
        except Exception as exc:                       # download blocked: TF-IDF stand-in, as the brief allows
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None).fit(INDEXED)
            _CACHE["embed"] = ("tfidf", vec)
            _CACHE["embed_error"] = f"{type(exc).__name__}"
    return _CACHE["embed"]


def embedding_name():
    kind, _ = _embedder()
    return EMBED_MODEL if kind == "sbert" else "TF-IDF cosine stand-in (embedding model could not be downloaded)"


def embed(texts):
    """Unit-length vectors (normalised) from the same model for documents and queries."""
    kind, model = _embedder()
    if kind == "sbert":
        return np.asarray(model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)
    X = model.transform(list(texts)).toarray().astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1, norms)


# ---------- Chroma ----------
def build_index():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    try:
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    except Exception:
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    col.add(ids=DOC_IDS, documents=INDEXED, embeddings=embed(INDEXED).tolist(),
            metadatas=[{"category": i.split("-")[1]} for i in DOC_IDS])
    return col


def collection():
    if "col" not in _CACHE:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            _CACHE["col"] = client.get_collection(COLLECTION, embedding_function=None)
        except Exception:
            _CACHE["col"] = build_index()
    return _CACHE["col"]


def dense(query, k=10, where=None):
    """Returns [(doc_id, cosine similarity)], similarity = 1 - cosine distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


# ---------- BM25 ----------
def bm25(query, k=10):
    if "bm25" not in _CACHE:
        from rank_bm25 import BM25Okapi
        _CACHE["bm25"] = BM25Okapi([tokenize(t) for t in INDEXED])
    scores = _CACHE["bm25"].get_scores(tokenize(query))
    order = np.argsort(-scores, kind="stable")
    return [(DOC_IDS[j], float(scores[j])) for j in order[:k] if scores[j] > 0]


# ---------- hybrid and re-ranking ----------
def hybrid(query, k=10):
    """Reciprocal rank fusion of the dense and BM25 top 10: score = 1/(k + rank_dense) + 1/(k + rank_bm25)."""
    fused = {}
    for ranking in (dense(query, 10), bm25(query, 10)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]


def _reranker():
    if "rerank" not in _CACHE:
        try:
            from sentence_transformers import CrossEncoder
            _CACHE["rerank"] = CrossEncoder(RERANK_MODEL)
        except Exception:
            _CACHE["rerank"] = None
    return _CACHE["rerank"]


def reranker_name():
    return RERANK_MODEL if _reranker() is not None else "none available (re-ranked row reported identical to hybrid)"


def rerank(query, k=10):
    cands = hybrid(query, 10)
    model = _reranker()
    if model is None:
        return cands[:k]
    scores = model.predict([(query, f"{d}: {TEXT_BY_ID[d]}") for d, _ in cands])
    return sorted(zip([d for d, _ in cands], map(float, scores)), key=lambda t: -t[1])[:k]


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "rerank": rerank}
