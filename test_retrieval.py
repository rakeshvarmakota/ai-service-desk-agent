"""Tests for chunking, the vector index and hybrid retrieval. No model or internet needed:
the embedding model is replaced by a tiny fake that turns words into vectors.
Run with:  python -m unittest test_retrieval -v"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ask
import chunker
import kb
import vector_index

LONG_ARTICLE = {
    "title": "Long Guide",
    "file": "long_guide.md",
    "text": "# Long Guide\n\nIntro line.\n\n## Alpha\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(8))
    + "\n\n## Beta\n\nShort section.",
}


def fake_embed(texts):
    """Bag-of-words vectors over a fixed vocabulary, normalized, so similar words mean similar vectors."""
    vocab = ["password", "reset", "vpn", "printer", "jam", "email", "reply", "link", "laptop", "login", "account"]
    vectors = []
    for text in texts:
        words = text.lower().split()
        vector = np.array([sum(w.startswith(v) for w in words) for v in vocab], dtype=np.float32)
        norm = np.linalg.norm(vector)
        vectors.append(vector / norm if norm else vector)
    return np.array(vectors)


class ChunkerTests(unittest.TestCase):
    def test_sections_split_at_headings(self):
        text = "# Title\n\nIntro.\n\n## One\n\nFirst.\n\n## Two\n\nSecond."
        self.assertEqual(chunker.split_sections(text), [("Title", "Intro."), ("One", "First."), ("Two", "Second.")])

    def test_short_article_is_one_chunk(self):
        article = {"title": "Short", "file": "short.md", "text": "# Short\n\nOne small paragraph."}
        chunks = chunker.chunk_article(article)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["file"], "short.md")

    def test_long_section_is_split_under_the_limit(self):
        chunks = chunker.chunk_article(LONG_ARTICLE, max_chars=400)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c["text"]) <= 400 for c in chunks))

    def test_no_text_is_lost_when_splitting(self):
        chunks = chunker.chunk_article(LONG_ARTICLE, max_chars=400)
        joined = "\n".join(c["text"] for c in chunks)
        for i in range(8):
            self.assertIn(f"Paragraph {i} ", joined)

    def test_neighbouring_chunks_overlap(self):
        alpha = [c for c in chunker.chunk_article(LONG_ARTICLE, max_chars=400) if c["section"] == "Alpha"]
        last_block_of_first = alpha[0]["text"].split("\n\n")[-1]
        self.assertIn(last_block_of_first, alpha[1]["text"])

    def test_chunk_ids_are_unique_and_carry_the_section(self):
        chunks = chunker.chunk_article(LONG_ARTICLE, max_chars=400)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        self.assertTrue(all(c["title"] == "Long Guide" for c in chunks))
        self.assertIn("Long Guide - Beta", chunker.chunk_context([c for c in chunks if c["section"] == "Beta"][0]))

    def test_real_knowledge_base_has_more_chunks_than_articles(self):
        articles = kb.load_articles()
        self.assertGreater(len(chunker.chunk_articles(articles)), len(articles))


class VectorIndexTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        self.items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        self.texts = ["password reset", "vpn connect", "printer jam"]

    def build(self, embed=fake_embed, texts=None):
        return vector_index.build_or_load(self.items, texts or self.texts, embed, "fake-model", 700, cache_dir=self.cache)

    def test_search_returns_the_closest_item_first(self):
        index = self.build()
        results = index.search(fake_embed(["reset my password"])[0], top_k=2, min_score=0.1)
        self.assertEqual(results[0][1]["id"], "a")

    def test_min_score_filters_unrelated_items(self):
        index = self.build()
        self.assertEqual(index.search(fake_embed(["lunch menu"])[0], top_k=3, min_score=0.3), [])

    def test_second_build_uses_the_saved_vectors(self):
        self.build()
        calls = []
        self.build(embed=lambda texts: calls.append(1) or fake_embed(texts))
        self.assertEqual(calls, [])

    def test_changed_text_rebuilds_and_removes_the_old_cache(self):
        self.build()
        calls = []
        self.build(embed=lambda texts: calls.append(1) or fake_embed(texts), texts=["password reset", "vpn connect", "printer jam fixed"])
        self.assertEqual(calls, [1])
        self.assertEqual(len(list(self.cache.glob("vectors-*.npy"))), 1)

    def test_damaged_cache_file_is_rebuilt_not_fatal(self):
        self.build()
        for path in self.cache.glob("vectors-*.npy"):
            path.write_bytes(b"not a real numpy file")
        index = self.build()
        self.assertEqual(index.search(fake_embed(["vpn"])[0], top_k=1)[0][1]["id"], "b")

    def test_unwritable_cache_folder_still_works(self):
        blocker = self.cache / "blocked"
        blocker.write_text("a file, not a folder")
        index = vector_index.build_or_load(self.items, self.texts, fake_embed, "fake-model", 700, cache_dir=blocker / "sub")
        self.assertEqual(len(index.items), 3)

    def test_one_vector_per_item_is_enforced(self):
        with self.assertRaises(ValueError):
            vector_index.VectorIndex(np.zeros((2, 4)), [{"id": "a"}])


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (
            patch.object(kb, "embed_texts", side_effect=fake_embed),
            patch.object(kb, "CACHE_DIR", Path(folder.name)),
            patch.object(kb, "_index", None),
            patch.object(kb, "_index_key", None),
            patch.object(kb, "_embeddings_disabled", False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_finds_the_right_passage_not_just_the_right_article(self):
        top = kb.search("how do I report a printer paper jam")[0]
        self.assertEqual(top["file"], "printers_and_scanners.md")
        self.assertEqual(top["section"], "Common problems")

    def test_returns_at_most_top_k_passages(self):
        self.assertLessEqual(len(kb.search("email", top_k=2)), 2)

    def test_unrelated_question_returns_nothing(self):
        self.assertEqual(kb.search("what is the lunch menu"), [])

    def test_falls_back_to_keywords_if_embeddings_fail(self):
        with patch.object(kb, "embed_texts", side_effect=RuntimeError("no model")):
            results = kb.search("vpn")
        self.assertEqual(results[0]["file"], "vpn_setup.md")

    def test_index_is_reused_between_questions(self):
        kb.search("vpn")
        first = kb._index
        kb.search("password")
        self.assertIs(kb._index, first)


class PromptTests(unittest.TestCase):
    PASSAGES = [
        {"title": "Email and Calendar", "section": "Mailbox full", "file": "email_and_calendar.md", "text": "Empty the junk folder."},
        {"title": "Email and Calendar", "section": "Meeting rooms", "file": "email_and_calendar.md", "text": "Book a room."},
        {"title": "VPN Setup", "section": "VPN Setup", "file": "vpn_setup.md", "text": "Install the app."},
    ]

    def test_prompt_labels_the_section_but_not_when_it_repeats_the_title(self):
        prompt = ask.build_prompt("question?", self.PASSAGES)
        self.assertIn('<article title="Email and Calendar" section="Mailbox full">', prompt)
        self.assertIn('<article title="VPN Setup">', prompt)

    def test_searched_files_are_listed_once_each(self):
        self.assertEqual(ask.unique_files(self.PASSAGES), ["email_and_calendar.md", "vpn_setup.md"])

    def test_cited_sources_are_deduplicated(self):
        self.assertEqual(ask.cited_sources("Empty the junk folder. Email and Calendar", self.PASSAGES), ["email_and_calendar.md"])

    def test_no_citation_when_no_title_is_mentioned(self):
        self.assertEqual(ask.cited_sources("I don't know.", self.PASSAGES), [])


if __name__ == "__main__":
    unittest.main()
