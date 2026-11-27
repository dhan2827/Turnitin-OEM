"""Semantic Scholar Graph API search with bounded, process-local throttling."""

import logging
import os
import re
import time
from threading import Lock
from urllib.parse import quote

import requests

from .academic_search_cache import cached_search, retry_delay
from .openalex import clean_search_query


logger = logging.getLogger("detector.academic_search")

SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "paperId,title,authors,abstract,year,externalIds,isOpenAccess,openAccessPdf"
TIMEOUT = (3.05, 8)
MAX_ATTEMPTS = 3
REQUEST_INTERVAL = 1.0
MAX_WAIT = 5.0
RATE_LIMIT_COOLDOWN = 30.0
RETRYABLE_STATUS = {500, 502, 503, 504}

_request_lock = Lock()
_next_request = 0.0


class SemanticScholarError(RuntimeError):
    pass


def configured_api_key():
    enabled = os.getenv("SEMANTIC_SCHOLAR_ENABLED", "").strip().casefold()
    if enabled in {"1", "true", "yes", "on"}:
        return os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    return ""


def _wait_for_request_slot():
    global _next_request
    deadline = time.monotonic() + MAX_WAIT
    while True:
        with _request_lock:
            now = time.monotonic()
            delay = _next_request - now
            if delay <= 0:
                _next_request = now + REQUEST_INTERVAL
                return
            if _next_request > deadline:
                logger.warning(
                    "[Semantic Scholar] request_skipped reason=rate_limit wait_s=%.2f budget_s=%.2f",
                    delay, MAX_WAIT,
                )
                raise SemanticScholarError("Batas laju Semantic Scholar tercapai.")
        time.sleep(delay)


def _defer_requests(delay):
    global _next_request
    with _request_lock:
        _next_request = max(_next_request, time.monotonic() + delay)


def _search_page(payload):
    if isinstance(payload, dict) and not {"error", "message"}.intersection(payload):
        data = payload.get("data")
        if isinstance(data, list) and (
            not data or any(isinstance(item, dict) and item.get("paperId") for item in data)
        ):
            return data
        # The relevance endpoint can omit data entirely for an empty first page.
        if (
            "data" not in payload
            and type(payload.get("total")) is int
            and payload["total"] == 0
            and type(payload.get("offset", 0)) is int
            and payload.get("offset", 0) == 0
            and payload.get("next") is None
        ):
            return []
    logger.warning("[Semantic Scholar] response_invalid reason=payload_shape")
    raise SemanticScholarError("Respons Semantic Scholar tidak valid.")


def _search(query, limit, api_key):
    for attempt in range(MAX_ATTEMPTS):
        _wait_for_request_slot()
        started = time.monotonic()
        try:
            response = requests.get(
                SEARCH_URL,
                params={"query": query, "limit": limit, "fields": FIELDS},
                headers={"x-api-key": api_key},
                timeout=TIMEOUT,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            retry = isinstance(error, (requests.Timeout, requests.ConnectionError)) and attempt + 1 < MAX_ATTEMPTS
            backoff = retry_delay(None, attempt) if retry else 0
            logger.warning(
                "[Semantic Scholar] attempt=%d/%d exception=%s duration_ms=%.0f retry=%s backoff_s=%.2f",
                attempt + 1, MAX_ATTEMPTS, type(error).__name__,
                (time.monotonic() - started) * 1000, retry, backoff,
            )
            if not retry:
                raise SemanticScholarError("Permintaan Semantic Scholar gagal.") from None
            time.sleep(backoff)
            continue

        status = response.status_code
        logger.info(
            "[Semantic Scholar] attempt=%d/%d http_status=%d duration_ms=%.0f",
            attempt + 1, MAX_ATTEMPTS, status, (time.monotonic() - started) * 1000,
        )

        if status == 200:
            try:
                payload = response.json()
            except ValueError as error:
                logger.warning("[Semantic Scholar] response_invalid exception=%s", type(error).__name__)
                raise SemanticScholarError("Respons Semantic Scholar tidak valid.") from None
            return _search_page(payload)

        retry_after = response.headers.get("Retry-After")
        if status == 429:
            delay = max(RATE_LIMIT_COOLDOWN, retry_delay(retry_after, attempt))
            _defer_requests(delay)
            logger.warning(
                "[Semantic Scholar] http_status=429 retry=False cooldown_s=%.2f retry_after_present=%s",
                delay, bool(retry_after),
            )
            raise SemanticScholarError("Batas laju Semantic Scholar tercapai.")

        if status not in RETRYABLE_STATUS:
            raise SemanticScholarError(f"Semantic Scholar mengembalikan HTTP {status}.")

        delay = retry_delay(retry_after, attempt)
        shared_cooldown = bool(retry_after)
        if shared_cooldown:
            _defer_requests(delay)
        retry = delay <= MAX_WAIT and attempt + 1 < MAX_ATTEMPTS
        logger.warning(
            "[Semantic Scholar] http_status=%d retry=%s backoff_s=%.2f retry_after_present=%s shared_cooldown=%s",
            status, retry, delay, bool(retry_after), shared_cooldown,
        )
        if not retry:
            break
        if not shared_cooldown:
            time.sleep(delay)

    raise SemanticScholarError("Semantic Scholar tidak tersedia setelah percobaan pencarian.")


def _source_record(paper):
    if not isinstance(paper, dict):
        return None
    paper_id = paper.get("paperId")
    title = paper.get("title")
    abstract = paper.get("abstract")
    if not all(isinstance(value, str) and value.strip() for value in (paper_id, title, abstract)):
        return None

    external_ids = paper.get("externalIds")
    doi = external_ids.get("DOI") if isinstance(external_ids, dict) else None
    doi = doi.strip() if isinstance(doi, str) else ""
    doi = doi.removeprefix("https://doi.org/")
    doi_url = f"https://doi.org/{doi}" if re.fullmatch(r"10\.\d{4,9}/[^\s]+", doi) else None

    pdf = paper.get("openAccessPdf")
    pdf_url = pdf.get("url") if isinstance(pdf, dict) and paper.get("isOpenAccess") is True else None
    oa_location = {"is_oa": True, "pdf_url": pdf_url} if isinstance(pdf_url, str) and pdf_url else None
    year = paper.get("year")
    authors = paper.get("authors")
    author_names = [
        name.strip()
        for author in authors
        if isinstance(author, dict) and isinstance(name := author.get("name"), str) and name.strip()
    ] if isinstance(authors, list) else []

    return {
        "source_id": f"semantic-scholar:{paper_id}",
        "title": title.strip(),
        "authors": author_names,
        "year": year if type(year) is int and 1 <= year <= 9999 else None,
        "doi": doi_url,
        "url": f"https://www.semanticscholar.org/paper/{quote(paper_id, safe='')}",
        "abstract": abstract.strip(),
        "text": abstract.strip(),
        "text_scope": "abstract",
        "fulltext_status": "abstract_only",
        "best_oa_location": oa_location,
    }


def search_semantic_scholar(query, *, per_page, api_key, refresh=False):
    query = clean_search_query(query)[:500].strip()
    if len(query) < 5:
        return []
    limit = max(1, min(per_page, 100))

    def load():
        papers = _search(query, limit, api_key)
        return [record for paper in papers if (record := _source_record(paper)) is not None]

    return cached_search(
        "Semantic Scholar", query, (SEARCH_URL, FIELDS, limit, api_key), load, refresh=refresh,
    )
