"""A small vector index: stores one embedding per chunk and finds the nearest ones to a question.

Embedding every chunk is the slow part (it runs a neural network), so the vectors are saved to
disk and only recomputed when the chunks, the model or the chunking settings change. The search
itself is one matrix multiplication, which is exact and instant for thousands of chunks. For
millions of chunks you would swap this class for an approximate index (FAISS, pgvector, ...);
the rest of the code only calls build_or_load() and search().
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_CACHE_DIR = Path(os.getenv("INDEX_CACHE_DIR") or Path(__file__).parent / ".index_cache")


def fingerprint(texts, model_name, max_chars):
    """A short id that changes whenever anything that affects the vectors changes."""
    payload = json.dumps([model_name, max_chars, texts], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class VectorIndex:
    def __init__(self, vectors, items):
        if len(vectors) != len(items):
            raise ValueError("Need exactly one vector per item")
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.items = items

    def search(self, query_vector, top_k=5, min_score=0.0):
        """Return [(similarity, item), ...], best first. Vectors must be normalized, so the dot
        product is the cosine similarity (1.0 = same meaning)."""
        if len(self.items) == 0:
            return []
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32)
        order = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.items[i]) for i in order if scores[i] >= min_score]


def build_or_load(items, texts, embed_fn, model_name, max_chars, cache_dir=None):
    """Return a VectorIndex for the items, using the saved vectors when they are still valid.

    items: the chunks. texts: the text to embed for each chunk. embed_fn: texts -> 2D array.
    """
    cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    path = cache_dir / f"vectors-{fingerprint(texts, model_name, max_chars)}.npy"

    if path.exists():
        try:
            vectors = np.load(path)
            if len(vectors) == len(items):
                return VectorIndex(vectors, items)
        except (OSError, ValueError):
            pass  # a damaged file is just a cache miss: rebuild below

    vectors = np.asarray(embed_fn(texts), dtype=np.float32)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, vectors)
        os.replace(temp, path)  # atomic, so a crash never leaves a half-written cache file
        for old in cache_dir.glob("vectors-*.npy"):  # remove vectors from older versions of the KB
            if old != path:
                old.unlink(missing_ok=True)
    except OSError as error:
        print(f"[index] Could not save the vector cache (continuing without it): {error}")
    return VectorIndex(vectors, items)
