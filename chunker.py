"""Splits knowledge base articles into small, self-contained chunks for retrieval.

Why chunk? A long article about many topics gets one blurry embedding, and sending the whole
article to the model wastes tokens. A chunk covers one topic, so the right passage is found
and only that passage is sent.

How: split at markdown headings first (a heading marks a topic change). If a section is still
longer than the limit, split it between paragraphs, carrying the last paragraph into the next
chunk (overlap) so a step that straddles the cut is not lost.
"""
import re

MAX_CHARS = 700  # about 120 words: one topic, small enough to embed precisely


def split_sections(text):
    """Return [(heading, body), ...]. Text before the first '##' belongs to the article title."""
    title = ""
    sections = []
    heading, lines = None, []

    def flush():
        body = "\n".join(lines).strip()
        if body:
            sections.append((heading if heading is not None else title, body))

    for line in text.splitlines():
        match = re.match(r"^(#{1,3})\s+(.*\S)\s*$", line)
        if match:
            level = len(match.group(1))
            if level == 1 and not title:
                title = match.group(2)
                continue
            flush()
            heading, lines = match.group(2), []
        else:
            lines.append(line)
    flush()
    return sections


def split_long_text(body, max_chars=MAX_CHARS, overlap_blocks=1):
    """Split one section into pieces of at most max_chars, between paragraphs, with overlap."""
    if len(body) <= max_chars:
        return [body]
    blocks = [block.strip() for block in re.split(r"\n\s*\n", body) if block.strip()]
    pieces, current = [], []
    for block in blocks:
        candidate = "\n\n".join(current + [block])
        if current and len(candidate) > max_chars:
            pieces.append("\n\n".join(current))
            current = current[-overlap_blocks:] if overlap_blocks else []
            # Drop the overlap if it would leave no room for the new block.
            if current and len("\n\n".join(current + [block])) > max_chars:
                current = []
        current.append(block)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_article(article, max_chars=MAX_CHARS):
    """Turn one article ({'title', 'text', 'file'}) into a list of chunks."""
    chunks = []
    for heading, body in split_sections(article["text"]):
        for piece in split_long_text(body, max_chars):
            chunks.append(
                {
                    "id": f"{article['file']}#{len(chunks)}",
                    "file": article["file"],
                    "title": article["title"],
                    "section": heading,
                    "text": piece,
                }
            )
    return chunks


def chunk_articles(articles, max_chars=MAX_CHARS):
    return [chunk for article in articles for chunk in chunk_article(article, max_chars)]


def chunk_context(chunk):
    """The text that gets embedded: the passage plus where it came from, so a bare
    step like 'Choose Share' still carries its article and section."""
    if chunk["section"] and chunk["section"] != chunk["title"]:
        return f"{chunk['title']} - {chunk['section']}\n{chunk['text']}"
    return f"{chunk['title']}\n{chunk['text']}"
