"""Tests for saved conversations. No key or internet needed.
Run with:  python -m unittest test_sessions -v"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sessions import SessionStore, to_plain


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clock = FakeClock()
        self.path = Path(folder.name) / "sessions.db"
        self.store = SessionStore(self.path, ttl_seconds=100, max_per_client=2, clock=self.clock)

    def test_a_saved_conversation_can_be_loaded(self):
        history = [{"role": "user", "content": "hi"}]
        self.store.save("s1", "alice", history)
        self.assertEqual(self.store.load("s1", "alice"), history)

    def test_unknown_session_is_none(self):
        self.assertIsNone(self.store.load("nope", "alice"))

    def test_another_client_cannot_load_it(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "secret"}])
        self.assertIsNone(self.store.load("s1", "bob"))

    def test_another_client_cannot_overwrite_it(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "original"}])
        self.store.save("s1", "bob", [{"role": "user", "content": "hijacked"}])
        self.assertEqual(self.store.load("s1", "alice")[0]["content"], "original")

    def test_saving_again_updates_the_conversation(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "one"}])
        self.store.save("s1", "alice", [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}])
        self.assertEqual(len(self.store.load("s1", "alice")), 2)

    def test_survives_a_restart(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "hi"}])
        restarted = SessionStore(self.path, ttl_seconds=100, max_per_client=2, clock=self.clock)
        self.assertEqual(restarted.load("s1", "alice")[0]["content"], "hi")

    def test_expires_after_the_time_limit(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "hi"}])
        self.clock.now += 101
        self.assertIsNone(self.store.load("s1", "alice"))

    def test_using_a_session_keeps_it_alive(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "hi"}])
        self.clock.now += 80
        self.store.save("s1", "alice", [{"role": "user", "content": "hi again"}])
        self.clock.now += 80
        self.assertIsNotNone(self.store.load("s1", "alice"))

    def test_limit_per_client(self):
        self.store.save("s1", "alice", [])
        self.assertTrue(self.store.can_start_new("alice"))
        self.store.save("s2", "alice", [])
        self.assertFalse(self.store.can_start_new("alice"))
        self.assertTrue(self.store.can_start_new("bob"))

    def test_expired_sessions_do_not_count_toward_the_limit(self):
        self.store.save("s1", "alice", [])
        self.store.save("s2", "alice", [])
        self.clock.now += 101
        self.assertTrue(self.store.can_start_new("alice"))

    def test_delete_only_your_own(self):
        self.store.save("s1", "alice", [{"role": "user", "content": "hi"}])
        self.assertFalse(self.store.delete("s1", "bob"))
        self.assertIsNotNone(self.store.load("s1", "alice"))
        self.assertTrue(self.store.delete("s1", "alice"))
        self.assertIsNone(self.store.load("s1", "alice"))


class ToPlainTests(unittest.TestCase):
    def test_sdk_blocks_become_plain_dicts(self):
        history = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": [
                SimpleNamespace(type="text", text="Let me check."),
                SimpleNamespace(type="tool_use", id="t1", name="create_ticket", input={"category": "VPN"}),
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]},
        ]
        plain = to_plain(history)
        self.assertEqual(plain[1]["content"][0], {"type": "text", "text": "Let me check."})
        self.assertEqual(plain[1]["content"][1]["name"], "create_ticket")
        self.assertEqual(plain[2], history[2])

    def test_thinking_blocks_keep_their_signature(self):
        history = [{"role": "assistant", "content": [
            SimpleNamespace(type="thinking", thinking="Checking the VPN article.", signature="sig-123"),
            SimpleNamespace(type="redacted_thinking", data="opaque-data"),
            SimpleNamespace(type="text", text="Here is the fix."),
        ]}]
        blocks = to_plain(history)[0]["content"]
        self.assertEqual(blocks[0], {"type": "thinking", "thinking": "Checking the VPN article.", "signature": "sig-123"})
        self.assertEqual(blocks[1], {"type": "redacted_thinking", "data": "opaque-data"})
        self.assertEqual(blocks[2]["text"], "Here is the fix.")

    def test_unknown_block_type_is_an_error_not_silent_data_loss(self):
        history = [{"role": "assistant", "content": [SimpleNamespace(type="mystery_block")]}]
        with self.assertRaises(ValueError):
            to_plain(history)

    def test_saved_blocks_survive_a_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SessionStore(Path(folder) / "s.db")
            history = [{"role": "assistant", "content": [SimpleNamespace(type="text", text="hello")]}]
            store.save("s1", "alice", history)
            self.assertEqual(store.load("s1", "alice")[0]["content"], [{"type": "text", "text": "hello"}])


if __name__ == "__main__":
    unittest.main()