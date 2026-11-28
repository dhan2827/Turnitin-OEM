"""Process-local Django cache and retry helpers for academic searches."""

import json
import logging
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from random import uniform

from django.conf import settings
from django.core.cache import cache
from django.utils.crypto import salted_hmac


logger = logging.getLogger("detector.academic_search")


def search_cache_key(namespace, *parts):
    # Neither queries, upload hashes nor user identifiers appear in cache keys.
    digest = salted_hmac(
        f"antikopas:{namespace}", json.dumps(parts, sort_keys=True), algorithm="sha256",
    ).hexdigest()
    return f"antikopas:{namespace}:{digest}"


def cached_search(provider, query, parameters, load, *, refresh=False):
    ttl = settings.ACADEMIC_SEARCH_CACHE_TTL_SECONDS
    empty_ttl = settings.ACADEMIC_SEARCH_EMPTY_TTL_SECONDS
    if not (ttl or empty_ttl):
        return load()

    key = search_cache_key("search-v4", provider, query, parameters)
    cached = None if refresh else cache.get(key)
    if cached is not None:
        logger.info("[%s] cache=hit candidates=%d", provider, len(cached))
        return cached

    logger.info("[%s] cache=%s", provider, "refresh" if refresh else "miss")
    results = load()
    # An exception never reaches this write, and [] has its own shorter lifetime.
    timeout = ttl if results else empty_ttl
    cache.set(key, results, timeout)
    return results


def retry_delay(retry_after, attempt):
    """Exponential backoff with jitter, preserving Retry-After as a lower bound."""
    minimum = 2 ** attempt
    if retry_after:
        try:
            minimum = max(0.0, float(int(retry_after)))
        except (ValueError, OverflowError):
            try:
                date = parsedate_to_datetime(retry_after)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                minimum = max(0.0, date.timestamp() - time.time())
            except (ValueError, OverflowError, TypeError, OSError):
                pass
    return minimum + uniform(0.0, 0.25)


class AcademicSearchError(RuntimeError):
    """The search could not produce a complete set of responses."""


def remaining_search_time(deadline):
    if deadline is None:
        return float("inf")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AcademicSearchError("Academic search budget exhausted.")
    return remaining


def bounded_search_sleep(delay, deadline):
    if delay >= remaining_search_time(deadline):
        raise AcademicSearchError("Academic search budget exhausted.")
    time.sleep(delay)
