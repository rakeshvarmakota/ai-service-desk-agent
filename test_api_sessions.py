"""API tests for saved conversations. The AI is replaced by a stub, so no key or internet is needed.
Needs httpx:  pip install -r requirements-dev.txt
Run with:  python -m unittest test_api_sessions -v"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Set the environment BEFORE importing the app, which checks for these at import time.
os.environ["ANTHROPIC_API_KEY"] = "test-key-not-used"
KEYS = "alice-key,bob-key"
os.environ.setdefault("API_KEYS", KEYS)  # only so the app can be imported; each test sets its own

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
import security  # noqa: E402
from sessions import SessionStore  # noqa: E402

ALICE = {"X-API-Key": "alice-key"}
BOB = {"X-API-Key": "bob-key"}


def fake_answer(question, history):
    """Behaves like the real answer(): adds the question and a reply to the history."""
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": [{"type": "text", "text": f"Reply to: {question}"}]})
    return f"Reply to: {question}", [], []


class SessionApiTests(unittest.TestCase):
    def setUp(self):
        keys_patcher = patch.dict(os.environ, {"API_KEYS": KEYS})
        keys_patcher.start()
        self.addCleanup(keys_patcher.stop)
        self.client = TestClient(api.app)
        for limiter in (security.chat_limiter, security.ticket_limiter, security.failed_auth_limiter):
            limiter.reset()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = SessionStore(Path(folder.name) / "sessions.db", max_per_client=2)
        for patcher in (patch.object(api, "store", self.store), patch.object(api, "answer", side_effect=fake_answer)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def chat(self, message, headers=ALICE, session_id=None):
        body = {"message": message}
        if session_id:
            body["session_id"] = session_id
        return self.client.post("/chat", json=body, headers=headers)

    def test_first_message_returns_a_session_id(self):
        response = self.chat("hello")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["session_id"])

    def test_the_conversation_continues_and_is_saved(self):
        session_id = self.chat("first").json()["session_id"]
        self.assertEqual(self.chat("second", session_id=session_id).status_code, 200)
        saved = self.store.load(session_id, security.client_id("alice-key"))
        self.assertEqual([m["role"] for m in saved], ["user", "assistant", "user", "assistant"])

    def test_the_conversation_survives_a_server_restart(self):
        session_id = self.chat("first").json()["session_id"]
        restarted = SessionStore(self.store.path, max_per_client=2)
        with patch.object(api, "store", restarted):
            self.assertEqual(self.chat("second", session_id=session_id).status_code, 200)

    def test_another_key_cannot_use_the_session(self):
        session_id = self.chat("private question").json()["session_id"]
        response = self.chat("what did they ask?", headers=BOB, session_id=session_id)
        self.assertEqual(response.status_code, 404)

    def test_unknown_session_id_is_404_not_a_new_session(self):
        self.assertEqual(self.chat("hi", session_id="made-up-id").status_code, 404)

    def test_failed_ai_call_saves_nothing(self):
        session_id = self.chat("first").json()["session_id"]
        owner = security.client_id("alice-key")
        before = self.store.load(session_id, owner)
        with patch.object(api, "answer", side_effect=api.APIError("boom", request=httpx.Request("POST", "https://example.com"), body=None)):
            self.assertEqual(self.chat("second", session_id=session_id).status_code, 502)
        self.assertEqual(self.store.load(session_id, owner), before)

    def test_limit_on_saved_conversations_per_key(self):
        self.assertEqual(self.chat("one").status_code, 200)
        self.assertEqual(self.chat("two").status_code, 200)
        self.assertEqual(self.chat("three").status_code, 429)
        self.assertEqual(self.chat("other key is fine", headers=BOB).status_code, 200)

    def test_delete_own_session(self):
        session_id = self.chat("hello").json()["session_id"]
        self.assertEqual(self.client.delete(f"/sessions/{session_id}", headers=ALICE).status_code, 204)
        self.assertEqual(self.chat("again", session_id=session_id).status_code, 404)

    def test_cannot_delete_someone_elses_session(self):
        session_id = self.chat("hello").json()["session_id"]
        self.assertEqual(self.client.delete(f"/sessions/{session_id}", headers=BOB).status_code, 404)
        self.assertEqual(self.chat("still here", session_id=session_id).status_code, 200)

    def test_delete_needs_a_key(self):
        self.assertEqual(self.client.delete("/sessions/anything").status_code, 401)


if __name__ == "__main__":
    unittest.main()