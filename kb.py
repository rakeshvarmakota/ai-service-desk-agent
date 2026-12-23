"""Loads the knowledge base, splits it into chunks and finds the passages that best match a question."""
import math
import re
from pathlib import Path

from chunker import MAX_CHARS, chunk_articles, chunk_context
from vector_index import DEFAULT_CACHE_DIR, build_or_load, fingerprint

KB_FOLDER = Path(__file__).parent / "knowledge_base"
KEYWORD_CUTOFF = 0.4  # keep keyword matches scoring at least 40% of the best one

# Common words that don't help with matching.
STOP_WORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "if", "in",
    "is", "it", "my", "of", "on", "or", "the", "to", "what", "when", "with", "you", "your",
}


def tokenize(text):
    """Turn text into a list of lowercase words, without the common words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def load_articles():
    """Read every .md file in the knowledge base folder."""
    articles = []
    for path in sorted(KB_FOLDER.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        articles.append({"title": title, "text": text, "file": path.name})
    return articles


def load_chunks():
    """Every article, split into chunks (one topic each)."""
    return chunk_articles(load_articles())


def keyword_search(question):
    """Rank chunks by the words they share with the question. Returns [(score, chunk), ...].

    Rare words count more than common ones (a word found in every chunk tells you nothing),
    and a match in the title or section heading counts more than one in the body. Chunks that
    score far below the best one are dropped so weak, accidental matches don't reach the model.
    """
    question_words = set(tokenize(question))
    chunks = load_chunks()
    words_in = [
        (set(tokenize(c["title"])), set(tokenize(c["section"])), tokenize(c["text"])) for c in chunks
    ]
    scored = []
    for chunk, (title_words, section_words, body_words) in zip(chunks, words_in):
        score = 0.0
        for word in question_words:
            weight = (3 if word in title_words else 0) + (2 if word in section_words else 0)
            weight += min(body_words.count(word), 3)
            if weight:
                containing = sum(1 for t, s, b in words_in if word in t or word in s or word in b)
                score += weight * math.log(1 + len(chunks) / containing)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if scored:
        best = scored[0][0]
        scored = [pair for pair in scored if pair[0] >= KEYWORD_CUTOFF * best]
    return scored


# ---- Embedding search -------------------------------------------------------
# An embedding turns text into a list of numbers that captures its MEANING, so
# "I can't log in" and "forgot my password" end up close together even though they
# share no words. This model also understands many languages, e.g. Spanish.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
# Chunks less similar than this to the question are ignored (so unrelated
# questions like "lunch menu" don't pull in random passages). Tune it with "python kb.py".
EMBED_MIN_SCORE = 0.30
CACHE_DIR = DEFAULT_CACHE_DIR  # where chunk vectors are saved between runs

_model = None
_embeddings_disabled = False
_index = None
_index_key = None


def embed_texts(texts):
    """Turn a list of texts into normalized vectors (one row per text)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # imported here: slow, and optional
        _model = SentenceTransformer(EMBED_MODEL)
    return _model.encode(texts, normalize_embeddings=True)


def get_index():
    """The vector index for the current knowledge base. Rebuilt only when the content changes."""
    global _index, _index_key
    chunks = load_chunks()
    texts = [chunk_context(chunk) for chunk in chunks]
    key = fingerprint(texts, EMBED_MODEL, MAX_CHARS)
    if _index is None or key != _index_key:
        _index = build_or_load(chunks, texts, embed_texts, EMBED_MODEL, MAX_CHARS, cache_dir=CACHE_DIR)
        _index_key = key
    return _index


def embedding_search(question, top_k=10):
    """Rank chunks by meaning. Returns [(similarity, chunk), ...], or None if embeddings are unavailable."""
    global _embeddings_disabled
    if _embeddings_disabled:
        return None
    try:
        index = get_index()
        question_vector = embed_texts([question])[0]
    except Exception as error:  # missing package, no internet for the first download, etc.
        _embeddings_disabled = True
        print(f"[kb] Embeddings unavailable, using keyword search only: {error}")
        return None
    return index.search(question_vector, top_k=top_k, min_score=EMBED_MIN_SCORE)


def search(question, top_k=3):
    """Hybrid search over chunks: merge the keyword ranking and the embedding ranking.

    Uses reciprocal rank fusion: each ranking gives a chunk 1 / (60 + rank) points,
    so a chunk that ranks well in either list (or both) rises to the top.
    """
    rankings = [keyword_search(question)]
    by_meaning = embedding_search(question)
    if by_meaning is not None:
        rankings.append(by_meaning)

    points, chunks = {}, {}
    for ranking in rankings:
        for rank, (_score, chunk) in enumerate(ranking):
            points[chunk["id"]] = points.get(chunk["id"], 0) + 1 / (60 + rank)
            chunks[chunk["id"]] = chunk
    best = sorted(points, key=points.get, reverse=True)
    return [chunks[chunk_id] for chunk_id in best[:top_k]]


if __name__ == "__main__":
    # Quick test: run "python kb.py" to see which passages match and how similar they are.
    print(f"{len(load_articles())} articles -> {len(load_chunks())} chunks")
    questions = [
        "How do I reset my password?",
        "I can't log in",
        "My VPN is not working",
        "\u00bfC\u00f3mo restablezco mi contrase\u00f1a?",
        "What is the lunch menu?",
        "How do I set up an out of office reply?",
        "I clicked a link in a strange email",
        "The printer says paper jam",
    ]
    label = lambda chunk: f"{chunk['file']} > {chunk['section']}"
    for question in questions:
        print(f"\n{question}")
        print("  keyword :", [(score, label(c)) for score, c in keyword_search(question)[:3]])
        meaning = embedding_search(question)
        if meaning is not None:
            print("  meaning :", [(round(score, 2), label(c)) for score, c in meaning[:3]])
        print("  hybrid  :", [label(c) for c in search(question)])