"""Unit tests for the rate limiter and key checking. Run with:  python -m unittest test_security -v"""
import unittest

from security import RateLimiter, client_id, is_valid_key


class FakeClock:
    """A clock the tests control, so they never have to wait."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RateLimiterTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.limiter = RateLimiter(limit=3, window=60, clock=self.clock)

    def test_allows_up_to_the_limit_then_blocks(self):
        for _ in range(3):
            self.assertEqual(self.limiter.check("a"), (True, 0))
        allowed, wait = self.limiter.check("a")
        self.assertFalse(allowed)
        self.assertEqual(wait, 60)

    def test_wait_time_counts_down(self):
        for _ in range(3):
            self.limiter.check("a")
        self.clock.advance(45)
        allowed, wait = self.limiter.check("a")
        self.assertFalse(allowed)
        self.assertEqual(wait, 15)

    def test_allows_again_after_the_window_passes(self):
        for _ in range(3):
            self.limiter.check("a")
        self.clock.advance(61)
        self.assertEqual(self.limiter.check("a"), (True, 0))

    def test_blocked_requests_do_not_extend_the_block(self):
        for _ in range(3):
            self.limiter.check("a")
        for _ in range(20):  # hammering while blocked
            self.limiter.check("a")
        self.clock.advance(61)
        self.assertEqual(self.limiter.check("a"), (True, 0))

    def test_clients_are_counted_separately(self):
        for _ in range(3):
            self.limiter.check("a")
        self.assertFalse(self.limiter.check("a")[0])
        self.assertTrue(self.limiter.check("b")[0])

    def test_window_slides(self):
        self.limiter.check("a")  # t=0
        self.clock.advance(30)
        self.limiter.check("a")  # t=30
        self.limiter.check("a")  # t=30
        self.assertFalse(self.limiter.check("a")[0])
        self.clock.advance(31)  # t=61: the first request has expired, two remain
        self.assertTrue(self.limiter.check("a")[0])

    def test_retry_after_does_not_count_a_request(self):
        for _ in range(10):
            self.assertEqual(self.limiter.retry_after("a"), 0)
        for _ in range(3):
            self.assertTrue(self.limiter.check("a")[0])

    def test_hit_counts_without_checking(self):
        for _ in range(3):
            self.limiter.hit("a")
        self.assertEqual(self.limiter.retry_after("a"), 60)

    def test_reset_clears_everything(self):
        for _ in range(3):
            self.limiter.check("a")
        self.limiter.reset()
        self.assertTrue(self.limiter.check("a")[0])


class KeyTests(unittest.TestCase):
    def test_accepts_a_valid_key(self):
        self.assertTrue(is_valid_key("key-two", ["key-one", "key-two"]))

    def test_rejects_wrong_missing_and_empty_keys(self):
        self.assertFalse(is_valid_key("nope", ["key-one"]))
        self.assertFalse(is_valid_key(None, ["key-one"]))
        self.assertFalse(is_valid_key("", ["key-one"]))

    def test_rejects_everything_when_no_keys_are_configured(self):
        self.assertFalse(is_valid_key("anything", []))

    def test_is_case_sensitive_and_needs_an_exact_match(self):
        self.assertFalse(is_valid_key("KEY-ONE", ["key-one"]))
        self.assertFalse(is_valid_key("key-one ", ["key-one"]))
        self.assertFalse(is_valid_key("key-on", ["key-one"]))

    def test_client_id_is_short_stable_and_hides_the_key(self):
        label = client_id("super-secret-key")
        self.assertEqual(label, client_id("super-secret-key"))
        self.assertEqual(len(label), 8)
        self.assertNotIn("secret", label)


if __name__ == "__main__":
    unittest.main()
