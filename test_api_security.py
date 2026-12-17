"""API tests for authentication and rate limiting. The AI is replaced by a stub, so no key or
internet is needed. Needs httpx:  pip install -r requirements-dev.txt
Run with:  python -m unittest test_api_security -v"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Set the environment BEFORE importing the app, which checks for these at import time.
os.environ["ANTHROPIC_API_KEY"] = "test-key-not-used"
KEYS = "good-key,other-key"
os.environ.setdefault("API_KEYS", KEYS)  # only so the app can be imported; each test sets its own

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
import security  # noqa: E402
from sessions import SessionStore  # noqa: E402

GOOD = {"X-API-Key": "good-key"}
BAD = {"X-API-Key": "wrong-key"}
BODY = {"message": "How do I reset my password?"}
STUB_REPLY = ("Use the self-service portal.", ["password_reset.md"], ["password_reset.md"])


class ApiSecurityTests(unittest.TestCase):
    def setUp(self):
        keys_patcher = patch.dict(os.environ, {"API_KEYS": KEYS})
        keys_patcher.start()
        self.addCleanup(keys_patcher.stop)
        self.client = TestClient(api.app)
        self.saved = {
            limiter: limiter.limit
            for limiter in (security.chat_limiter, security.ticket_limiter, security.failed_auth_limiter)
        }
        for limiter in self.saved:
            limiter.reset()
        patcher = patch.object(api, "answer", return_value=STUB_REPLY)
        patcher.start()
        self.addCleanup(patcher.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store_patcher = patch.object(api, "store", SessionStore(Path(folder.name) / "sessions.db"))
        store_patcher.start()
        self.addCleanup(store_patcher.stop)

    def tearDown(self):
        for limiter, limit in self.saved.items():
            limiter.limit = limit
            limiter.reset()

    def test_health_is_public(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_chat_without_a_key_is_rejected(self):
        self.assertEqual(self.client.post("/chat", json=BODY).status_code, 401)

    def test_chat_with_a_wrong_key_is_rejected(self):
        self.assertEqual(self.client.post("/chat", json=BODY, headers=BAD).status_code, 401)

    def test_chat_with_a_valid_key_works(self):
        response = self.client.post("/chat", json=BODY, headers=GOOD)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], ["password_reset.md"])

    def test_every_configured_key_works(self):
        response = self.client.post("/chat", json=BODY, headers={"X-API-Key": "other-key"})
        self.assertEqual(response.status_code, 200)

    def test_tickets_need_a_key(self):
        missing = {"error": "Ticket not found"}  # stub, so the test never touches the real database
        with patch.object(api.tickets, "get_ticket", return_value=missing):
            self.assertEqual(self.client.get("/tickets/1").status_code, 401)
            self.assertEqual(self.client.get("/tickets/1", headers=GOOD).status_code, 404)

    def test_chat_is_rate_limited(self):
        security.chat_limiter.limit = 2
        self.assertEqual(self.client.post("/chat", json=BODY, headers=GOOD).status_code, 200)
        self.assertEqual(self.client.post("/chat", json=BODY, headers=GOOD).status_code, 200)
        blocked = self.client.post("/chat", json=BODY, headers=GOOD)
        self.assertEqual(blocked.status_code, 429)
        self.assertGreaterEqual(int(blocked.headers["Retry-After"]), 1)

    def test_each_key_has_its_own_limit(self):
        security.chat_limiter.limit = 1
        self.assertEqual(self.client.post("/chat", json=BODY, headers=GOOD).status_code, 200)
        self.assertEqual(self.client.post("/chat", json=BODY, headers=GOOD).status_code, 429)
        other = {"X-API-Key": "other-key"}
        self.assertEqual(self.client.post("/chat", json=BODY, headers=other).status_code, 200)

    def test_guessing_keys_gets_blocked_even_for_the_right_key(self):
        security.failed_auth_limiter.limit = 3
        for _ in range(3):
            self.assertEqual(self.client.post("/chat", json=BODY, headers=BAD).status_code, 401)
        self.assertEqual(self.client.post("/chat", json=BODY, headers=BAD).status_code, 429)
        # While blocked the key is not even checked, so guessing cannot succeed.
        self.assertEqual(self.client.post("/chat", json=BODY, headers=GOOD).status_code, 429)

    def test_rejected_requests_never_reach_the_ai(self):
        self.client.post("/chat", json=BODY)
        self.client.post("/chat", json=BODY, headers=BAD)
        api.answer.assert_not_called()


if __name__ == "__main__":
    unittest.main()