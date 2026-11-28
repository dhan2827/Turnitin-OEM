"""Opt-in academic search adapters. PDF validation remains in the existing pipeline."""

import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote, urlsplit

import requests

from .academic_search_cache import (
    AcademicSearchError, bounded_search_sleep, cached_search, remaining_search_time,
    retry_delay, search_cache_key,
)
from .shared_rate_limit import update_slot

logger = logging.getLogger("detector.academic_search")


def text(value):
    return value.strip() if isinstance(value, str) else ""


def objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


class AbstractText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain_abstract(value):
    value = text(value)
    if "<" not in value:
        return value
    parser = AbstractText()
    parser.feed(value)
    return " ".join(" ".join(parser.parts).split())


def doi_url(value):
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text(value), flags=re.I)
    return f"https://doi.org/{doi}" if re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi, re.I) else None


def https_links(values):
    links = []
    for value in values:
        try:
            parsed = urlsplit(text(value))
            if parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password:
                links.append(text(value))
        except ValueError:
            continue
    return list(dict.fromkeys(links))


def is_pdf(url):
    try:
        return urlsplit(text(url)).path.lower().endswith(".pdf")
    except ValueError:
        return False


OPEN_LICENSE = re.compile(
    r"^https?://creativecommons\.org/(?:licenses/by(?:-sa)?|publicdomain/(?:zero|mark))/", re.I,
)


def source_record(provider, identifier, title, abstract, authors, date, doi, work_type,
                  *, fulltext=(), pdfs=(), country="", licenses=(), publication_type=""):
    abstract = plain_abstract(abstract)
    doi = doi_url(doi)
    year = re.match(r"^([1-9]\d{3})(?:\b|$)", str(date))
    links = https_links(fulltext)
    pdfs = https_links(pdfs)
    return {
        "source_id": f"{provider}:{identifier}" if identifier else "",
        "title": text(title), "abstract": abstract, "text": abstract,
        "authors": [name.strip() for name in authors if text(name)],
        "year": int(year[1]) if year else None, "doi": doi, "url": doi or (links[0] if links else ""),
        "type": work_type, "text_scope": "abstract", "fulltext_status": "abstract_only",
        "fulltext_urls": links, "locations": [{"is_oa": True, "pdf_url": url} for url in pdfs],
        "journal_country": country, "license_urls": licenses,
        "publication_type": publication_type or work_type,
    }


def normalize_doaj(item):
    bib = item.get("bibjson")
    if not isinstance(bib, dict):
        raise AcademicSearchError("Invalid article metadata.")
    journal = bib.get("journal") or {}
    links = [link for link in objects(bib.get("link")) if text(link.get("type")).lower() == "fulltext"]
    return source_record(
        "doaj", item.get("id"), bib.get("title"), bib.get("abstract"),
        [author.get("name") for author in objects(bib.get("author"))], bib.get("year"),
        next((entry.get("id") for entry in objects(bib.get("identifier"))
              if text(entry.get("type")).lower() == "doi"), None), "article",
        fulltext=[link.get("url") for link in links],
        pdfs=[link.get("url") for link in links if text(link.get("content_type")).upper() == "PDF"
              or is_pdf(link.get("url"))],
        country=text(journal.get("country")) if isinstance(journal, dict) else "",
    )


def normalize_crossref(item):
    titles = item.get("title")
    issued = item.get("issued")
    parts = issued.get("date-parts") if isinstance(issued, dict) else None
    first_date = parts[0] if isinstance(parts, list) and parts and isinstance(parts[0], list) else []
    licenses = [entry.get("URL") for entry in objects(item.get("license")) if text(entry.get("URL"))]
    # Crossref text-mining links can be paywalled. Keep the metadata URL but only
    # consider explicitly open links whose license applies to that content version.
    links = objects(item.get("link"))
    open_versions = {
        entry.get("content-version") for entry in objects(item.get("license"))
        if entry.get("content-version") and OPEN_LICENSE.match(text(entry.get("URL")))
    }
    return source_record(
        "crossref", item.get("DOI"), titles[0] if isinstance(titles, list) and titles else "",
        item.get("abstract"),
        [text(author.get("name")) or " ".join(filter(None, (text(author.get("given")), text(author.get("family")))))
         for author in objects(item.get("author"))],
        first_date[0] if first_date else None,
        item.get("DOI"), "article" if item.get("type") == "journal-article" else "other",
        fulltext=[link.get("URL") for link in links],
        pdfs=[link.get("URL") for link in links if link.get("content-version") in open_versions
              and link.get("content-type") == "application/pdf"],
        licenses=licenses, publication_type=text(item.get("type")),
    )


def vocabulary(value):
    if isinstance(value, dict):
        return {text(value.get(key)).casefold() for key in ("id", "label", "value")}
    return {text(value).casefold()}


JOURNAL_ARTICLE = {"article", "journal article", "journal-article", "research article",
                   "http://purl.org/coar/resource_type/c_6501", "https://purl.org/coar/resource_type/c_6501"}


def normalize_openaire(item):
    instances = objects(item.get("instances"))
    types = vocabulary(item.get("publicationType"))
    links = []
    pdfs = []
    for instance in instances:
        types |= vocabulary(instance.get("type"))
        urls = instance.get("urls")
        if isinstance(urls, list):
            links.extend(urls)
            if vocabulary(instance.get("accessRight")) & {
                "open", "open access", "openaccess", "http://purl.org/coar/access_right/c_abf2",
            }:
                pdfs.extend(url for url in urls if is_pdf(url))
    descriptions = item.get("descriptions")
    abstract = next((value for value in descriptions if text(value)), "") if isinstance(descriptions, list) else ""
    return source_record(
        "openaire", item.get("id"), item.get("mainTitle"), abstract,
        [author.get("fullName") or author.get("name") for author in objects(item.get("authors"))],
        item.get("publicationDate"),
        next((pid.get("value") for pid in objects(item.get("pids")) if text(pid.get("scheme")).casefold() == "doi"), None),
        "article" if types & JOURNAL_ARTICLE else "other", fulltext=links, pdfs=pdfs,
        publication_type=", ".join(sorted(types - {""})),
    )


def normalize_core(item):
    authors = item.get("authors")
    urls = [item.get("downloadUrl")]
    links = objects(item.get("links"))
    urls.extend(link.get("url") for link in links if text(link.get("type")).casefold() == "download")
    kind = vocabulary(item.get("documentType"))
    license_url = text(item.get("license"))
    # A journal and article label together are adequate when the type is generic.
    article = bool(kind & (JOURNAL_ARTICLE - {"article"})) or (
        bool(objects(item.get("journals"))) and kind == {"article"}
    )
    return source_record(
        "core", item.get("id"), item.get("title"), item.get("abstract"),
        [author.get("name") if isinstance(author, dict) else author for author in authors]
        if isinstance(authors, list) else [],
        item.get("yearPublished"), item.get("doi"), "article" if article else "other",
        fulltext=urls, pdfs=[url for url in urls if is_pdf(url) and OPEN_LICENSE.match(license_url)],
        licenses=https_links([license_url]), publication_type=", ".join(sorted(kind - {""})),
    )


DOAJ_COMMON_WORDS = {
    "dan", "dari", "dalam", "dengan", "ini", "itu", "oleh", "pada", "sebagai",
    "terhadap", "untuk", "yang", "and", "for", "from", "the", "this", "with",
}


def doaj_keyword_query(query):
    # Only Unicode letters and numbers can enter DOAJ's query-string syntax.
    # Quote each token individually so keywords such as OR remain literal.
    tokens = tuple(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    keywords = [token for token in tokens if len(token) >= 3 and token not in DOAJ_COMMON_WORDS]
    terms = " OR ".join(f'"{token}"' for token in (keywords or tokens)[:12])
    return f"title:({terms}) OR bibjson.abstract:({terms})" if terms else ""


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    interval: int
    normalize: object
    credential: str = ""

    @property
    def identity(self):
        return (self.name, self.url, self.interval, self.credential, 2 if self.name == "doaj" else 1)

    def request(self, query, limit):
        headers = {"User-Agent": "AntiKopas/1.0 (academic metadata search)"}
        if self.name == "openaire":
            params = {"search": query, "page_size": limit}
        elif self.name == "doaj":
            expression = doaj_keyword_query(query)
            if not expression:
                raise ValueError("DOAJ search requires at least one word.")
            return self.url + "/" + quote(expression, safe=""), {"pageSize": limit}, headers
        elif self.name == "crossref":
            params = {"query.bibliographic": query, "filter": "type:journal-article", "rows": limit}
            if self.credential:
                params["mailto"] = self.credential
        else:
            params = {"q": query, "limit": limit}
            if self.credential:
                headers["Authorization"] = f"Bearer {self.credential}"
        return self.url, params, headers

    def records(self, payload):
        envelope = payload if isinstance(payload, dict) else {}
        if self.name == "crossref":
            envelope = envelope.get("message")
        key = "items" if self.name == "crossref" else "results"
        items = envelope.get(key) if isinstance(envelope, dict) else None
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise AcademicSearchError("Invalid academic provider response.")
        records = [self.normalize(item) for item in items]
        if records and not any(record["title"] for record in records):
            raise AcademicSearchError("Missing article metadata in academic provider response.")
        return records

    def search(self, query, *, limit, refresh, deadline):
        if self.name == "doaj" and not doaj_keyword_query(query):
            return []
        return cached_search(self.name, query, (self.identity, limit),
                             lambda: self._search(query, limit, deadline), refresh=refresh)

    def _search(self, query, limit, deadline):
        url, params, headers = self.request(query, limit)
        # Share the provider quota even when different credentials are configured.
        key = search_cache_key("academic-provider-rate", self.name)
        for attempt in range(2):
            try:
                remaining_search_time(deadline)
                while delay := update_slot(key, self.interval):
                    bounded_search_sleep(delay, deadline)
            except (OSError, sqlite3.Error, ValueError) as error:
                logger.warning("provider=%s coordinator_error=%s", self.name, type(error).__name__)
                raise AcademicSearchError("Academic search coordinator unavailable.") from None

            timeout = min(7, remaining_search_time(deadline) / 2)
            started = time.monotonic()
            try:
                response = requests.get(url, params=params, headers=headers, timeout=timeout, allow_redirects=False)
            except (requests.Timeout, requests.ConnectionError) as error:
                logger.warning("provider=%s exception=%s attempt=%d", self.name, type(error).__name__, attempt + 1)
                if attempt:
                    break
                bounded_search_sleep(retry_delay(None, attempt), deadline)
                continue
            except requests.RequestException as error:
                logger.warning("provider=%s exception=%s", self.name, type(error).__name__)
                raise AcademicSearchError("Academic search request failed.") from None

            status = response.status_code
            logger.info("provider=%s http_status=%d attempt=%d duration_ms=%.0f", self.name, status,
                        attempt + 1, (time.monotonic() - started) * 1000)
            if status == 200:
                try:
                    return self.records(response.json())
                except (ValueError, TypeError) as error:
                    logger.warning("provider=%s invalid_response=%s", self.name, type(error).__name__)
                    raise AcademicSearchError("Invalid academic provider response.") from None
            if status == 429 or (status in {500, 502, 503, 504} and response.headers.get("Retry-After")):
                delay = max(30, retry_delay(response.headers.get("Retry-After"), attempt))
                try:
                    update_slot(key, self.interval, cooldown=delay)
                except (OSError, sqlite3.Error, ValueError) as error:
                    logger.warning("provider=%s cooldown_error=%s", self.name, type(error).__name__)
                break  # Let the scan prefer its complete snapshot over another 429.
            if status not in {500, 502, 503, 504} or attempt:
                break
            bounded_search_sleep(retry_delay(None, attempt), deadline)
        raise AcademicSearchError("Academic provider unavailable.")


class AcademicProviderManager:
    def __init__(self):
        self.providers = (
            Provider("openaire", "https://api.openaire.eu/graph/v4/research-products", 2, normalize_openaire),
            Provider("doaj", "https://doaj.org/api/search/articles", 2, normalize_doaj),
            Provider("crossref", "https://api.crossref.org/works", 2, normalize_crossref,
                     os.getenv("CROSSREF_MAILTO", "").strip()),
            Provider("core", "https://api.core.ac.uk/v3/search/works/", 10, normalize_core,
                     os.getenv("CORE_API_KEY", "").strip()),
        )
        self.active = tuple(
            provider for provider in self.providers
            if os.getenv(f"{provider.name.upper()}_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}
        )
