"""API-key authentication and rate limiting for the service desk API."""
import hashlib
import hmac
import math
import os
import threading
import time
from collections import deque

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

# ---- Authentication ---------------------------------------------------------
# Clients send their key in the X-API-Key header. The valid keys live in the
# API_KEYS environment variable (comma-separated), never in the code.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def load_api_keys():
    """Read the allowed keys from the API_KEYS environment variable."""
    raw = os.getenv("API_KEYS", "")
    return [key.strip() for key in raw.split(",") if key.strip()]


def is_valid_key(provided, valid_keys):
    """Check a key in constant time.

    A normal == comparison stops at the first wrong character, so how long it takes
    can leak how much of a guess was right. hmac.compare_digest always takes the same time.
    """
    if not provided:
        return False
    matched = False
    for key in valid_keys:
        if hmac.compare_digest(provided.encode(), key.encode()):
            matched = True  # keep looping: do not stop early
    return matched


def client_id(api_key):
    """A short, non-reversible label for a key, safe to use in logs and as a rate-limit bucket."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:8]


# ---- Rate limiting ----------------------------------------------------------
class RateLimiter:
    """Sliding-window limiter: at most `limit` requests per `window` seconds for each client.

    State is kept in memory, so it resets on restart and is not shared between several
    server processes. A real deployment with more than one instance would use Redis.
    """

    MAX_TRACKED_CLIENTS = 10_000  # stops the dictionary growing forever

    def __init__(self, limit, window, clock=time.monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock  # can be replaced in tests so they don't have to wait
        self._hits = {}  # client -> deque of request times
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in several threads

    def _recent(self, client, now):
        """The client's request times inside the current window (oldest first)."""
        hits = self._hits.setdefault(client, deque())
        cutoff = now - self.window
        while hits and hits[0] <= cutoff:
            hits.popleft()
        return hits

    def _retry_after(self, hits, now):
        """Whole seconds until the oldest request leaves the window (at least 1)."""
        return max(1, math.ceil(hits[0] + self.window - now))

    def check(self, client):
        """Count one request. Returns (allowed, seconds_to_wait)."""
        with self._lock:
            now = self.clock()
            hits = self._recent(client, now)
            if len(hits) >= self.limit:
                return False, self._retry_after(hits, now)  # blocked requests are not counted
            hits.append(now)
            self._prune(now)
            return True, 0

    def retry_after(self, client):
        """Seconds the client must wait, or 0 if it is under the limit. Does not count a request."""
        with self._lock:
            now = self.clock()
            hits = self._recent(client, now)
            return self._retry_after(hits, now) if len(hits) >= self.limit else 0

    def hit(self, client):
        """Count one event without checking the limit (used for failed logins)."""
        with self._lock:
            now = self.clock()
            self._recent(client, now).append(now)
            self._prune(now)

    def reset(self):
        with self._lock:
            self._hits.clear()

    def _prune(self, now):
        if len(self._hits) <= self.MAX_TRACKED_CLIENTS:
            return
        for client in list(self._hits):
            if not self._recent(client, now):
                del self._hits[client]


def _int_setting(name, default):
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


WINDOW_SECONDS = _int_setting("RATE_LIMIT_WINDOW", 60)
# /chat calls the paid model, so it gets the tightest limit. Ticket lookups are cheap.
chat_limiter = RateLimiter(_int_setting("CHAT_RATE_LIMIT", 10), WINDOW_SECONDS)
ticket_limiter = RateLimiter(_int_setting("TICKET_RATE_LIMIT", 60), WINDOW_SECONDS)
# Counts wrong keys per IP address, to slow down anyone guessing keys.
failed_auth_limiter = RateLimiter(_int_setting("FAILED_AUTH_LIMIT", 10), WINDOW_SECONDS)


def too_many_requests(wait, message):
    return HTTPException(
        status_code=429,
        detail=message,
        headers={"Retry-After": str(wait)},
    )


def require_api_key(request: Request, provided: str | None = Depends(api_key_header)):
    """FastAPI dependency: returns the caller's client id, or raises 401 / 429."""
    ip = request.client.host if request.client else "unknown"

    # Refuse to even look at the key while this address is guessing too fast.
    wait = failed_auth_limiter.retry_after(ip)
    if wait:
        raise too_many_requests(wait, "Too many failed attempts. Try again later.")

    if not is_valid_key(provided, load_api_keys()):
        failed_auth_limiter.hit(ip)
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
    return client_id(provided)


def rate_limited(limiter):
    """Build a dependency that checks the API key, then the given limiter."""

    def dependency(client: str = Depends(require_api_key)):
        allowed, wait = limiter.check(client)
        if not allowed:
            raise too_many_requests(wait, "Rate limit exceeded. Slow down and try again later.")
        return client

    return dependency
