"""Rebuild the persisted Chroma collection (chroma_store/ is gitignored).
Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
from app.retrieval import build_index, embedding_name

col = build_index()
print(f"Built collection '{col.name}' with {col.count()} documents using {embedding_name()}")
