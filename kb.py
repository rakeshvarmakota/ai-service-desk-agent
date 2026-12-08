"""Loads the knowledge base articles and finds the ones that best match a question."""
import re
from pathlib import Path

KB_FOLDER = Path(__file__).parent / "knowledge_base"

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


def keyword_search(question):
    """Rank articles by how many words they share with the question. Returns [(score, article), ...]."""
    question_words = set(tokenize(question))
    scored = []
    for article in load_articles():
        title_words = tokenize(article["title"])
        body_words = tokenize(article["text"])
        # A match in the title counts 3 times as much as a match in the body.
        score = sum(3 for word in title_words if word in question_words)
        score += sum(1 for word in body_words if word in question_words)
        if score > 0:
            scored.append((score, article))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


# ---- Embedding search -------------------------------------------------------
# An embedding turns text into a list of numbers that captures its MEANING, so
# "I can't log in" and "forgot my password" end up close together even though they
# share no words. This model also understands many languages, e.g. Spanish.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
# Articles less similar than this to the question are ignored (so unrelated
# questions like "lunch menu" don't pull in random articles). Tune it with "python kb.py".
EMBED_MIN_SCORE = 0.30

_model = None
_embeddings_disabled = False
_article_vectors = {}


def embed_texts(texts):
    """Turn a list of texts into normalized vectors (one row per text)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # imported here: slow, and optional
        _model = SentenceTransformer(EMBED_MODEL)
    return _model.encode(texts, normalize_embeddings=True)


def embedding_search(question):
    """Rank articles by meaning. Returns [(similarity, article), ...], or None if embeddings are unavailable."""
    global _embeddings_disabled
    if _embeddings_disabled:
        return None
    try:
        articles = load_articles()
        # Embed each article once and remember it.
        missing = [a for a in articles if a["file"] not in _article_vectors]
        if missing:
            for article, vector in zip(missing, embed_texts([a["text"] for a in missing])):
                _article_vectors[article["file"]] = vector
        question_vector = embed_texts([question])[0]
    except Exception as error:  # missing package, no internet for the first download, etc.
        _embeddings_disabled = True
        print(f"[kb] Embeddings unavailable, using keyword search only: {error}")
        return None
    # Vectors are normalized, so a dot product is the cosine similarity (1.0 = same meaning).
    scored = [(float(question_vector @ _article_vectors[a["file"]]), a) for a in articles]
    scored = [pair for pair in scored if pair[0] >= EMBED_MIN_SCORE]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


def search(question, top_k=2):
    """Hybrid search: merge the keyword ranking and the embedding ranking.

    Uses reciprocal rank fusion: each ranking gives an article 1 / (60 + rank) points,
    so an article that ranks well in either list (or both) rises to the top.
    """
    rankings = [keyword_search(question)]
    by_meaning = embedding_search(question)
    if by_meaning is not None:
        rankings.append(by_meaning)

    points, articles = {}, {}
    for ranking in rankings:
        for rank, (_score, article) in enumerate(ranking):
            points[article["file"]] = points.get(article["file"], 0) + 1 / (60 + rank)
            articles[article["file"]] = article
    best = sorted(points, key=points.get, reverse=True)
    return [articles[file] for file in best[:top_k]]


if __name__ == "__main__":
    # Quick test: run "python kb.py" to see which articles match and how similar they are.
    questions = [
        "How do I reset my password?",
        "I can't log in",
        "My VPN is not working",
        "\u00bfC\u00f3mo restablezco mi contrase\u00f1a?",
        "What is the lunch menu?",
    ]
    for question in questions:
        print(f"\n{question}")
        print("  keyword :", [(score, a["file"]) for score, a in keyword_search(question)])
        meaning = embedding_search(question)
        if meaning is not None:
            print("  meaning :", [(round(score, 2), a["file"]) for score, a in meaning])
        print("  hybrid  :", [a["file"] for a in search(question)])