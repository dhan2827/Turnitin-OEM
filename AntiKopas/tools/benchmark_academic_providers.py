"""One metadata-only request per selected academic provider."""
import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from detector.services.academic_providers import AcademicProviderManager, doi_url  # noqa: E402
from detector.services.openalex import OPENALEX_API_KEY, OPENALEX_URL, build_source_record, clean_search_query  # noqa: E402

QUERY = "pendidikan Indonesia"
LIMIT = 10


def keys(record):
    title = unicodedata.normalize("NFKC", (record["title"] or "")).casefold()
    return doi_url(record.get("doi")), " ".join(re.findall(r"\w+", title))


HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"}
DIAGNOSTIC_TARGETS = {
    "openaire": ("api.openaire.eu", {"/graph/v4/research-products", "/graph/v4/research-products/"}),
    "core": ("api.core.ac.uk", {"/v3/search/works", "/v3/search/works/"}),
}


def diagnostic_headers(provider, headers):
    host, paths = DIAGNOSTIC_TARGETS[provider]
    allow = headers.get("Allow")
    if allow is not None:
        methods = sorted({token.strip().upper() for token in allow.split(",")} & HTTP_METHODS)
        print(f"  Allow: {', '.join(methods) or '[suppressed]'}")
    location = headers.get("Location")
    if location is not None:
        try:
            parsed = urlsplit(location)
            trusted = (
                (parsed.scheme == "https" and parsed.netloc.lower() == host)
                or (not parsed.scheme and not parsed.netloc and location.startswith("/") and not location.startswith("//"))
            )
            safe = f"https://{host}{parsed.path}" if trusted and parsed.path in paths else "[suppressed]"
        except ValueError:
            safe = "[suppressed]"
        print(f"  Location: {safe}")


def measure(name, url, params, headers, parse):
    started = time.monotonic()
    try:
        response = requests.get(url, params=params, headers=headers, timeout=(4, 12), allow_redirects=False)
    except requests.exceptions.ProxyError:
        print(f"{name}: proxy blocked/unavailable ({time.monotonic() - started:.2f}s)")
        return None
    except requests.RequestException as error:
        print(f"{name}: {type(error).__name__} ({time.monotonic() - started:.2f}s)")
        return None
    print(f"{name}: HTTP {response.status_code}, {time.monotonic() - started:.2f}s")
    if response.status_code != 200:
        if name in DIAGNOSTIC_TARGETS:
            diagnostic_headers(name, response.headers)
        if response.status_code in (429, 503):
            from detector.services.academic_search_cache import retry_delay
            minimum = max(30, retry_delay(response.headers.get("Retry-After"), 0))
            print(f"  No retry. Wait at least {int(minimum) + 1}s before running this provider again.")
        return None
    try:
        return parse(response.json())
    except (ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        print("  Unexpected response format.")
        return None


def baseline_records(payload):
    items = payload["results"]
    if not isinstance(items, list):
        raise ValueError("Invalid result list")
    return [
        {**record, "type": work.get("type", ""),
         "journal_country": ((work.get("primary_location") or {}).get("source") or {}).get("country_code") or ""}
        for work in items if (record := build_source_record(work)) is not None
    ]


def eligible(record):
    return (bool(record["title"]) and bool(keys(record)[0]) and record.get("type", "") in ("", "article")
            and len(record.get("text", "").split()) >= 20)


def summarize(records, baseline):
    distinct = []
    seen_doi, seen_title = set(), set()
    valid = [record for record in records if eligible(record)]
    for record in valid:
        doi, title = keys(record)
        if doi not in seen_doi and title not in seen_title:
            distinct.append(record)
        seen_doi.add(doi)
        seen_title.add(title)
    doi_set, title_set = baseline or (set(), set())
    novel = [record for record in distinct if keys(record)[0] not in doi_set and keys(record)[1] not in title_set]
    def indonesia(record):
        return record.get("journal_country", "").upper() in {"ID", "IDN", "INDONESIA"}
    pdf_count = sum(any(location.get("is_oa") and location.get("pdf_url")
                        for location in [record.get("best_oa_location") or {}, *record.get("locations", [])])
                    for record in records)
    print(f"  records={len(records)} doi={sum(bool(keys(r)[0]) for r in records)} "
          f"abstract={sum(bool(r.get('text')) for r in records)} "
          f"fulltext_links={sum(bool(r.get('fulltext_urls') or (r.get('best_oa_location') or {}).get('pdf_url')) for r in records)} "
          f"oa_pdf_links={pdf_count} eligible={len(valid)} duplicates={len(valid)-len(distinct)}")
    if baseline is not None:
        print(f"  unique_vs_openalex={len(novel)} confirmed_indonesian_journal={sum(map(indonesia, novel))} "
              f"journal_country_unknown={sum(not r.get('journal_country') for r in novel)}")
    return seen_doi, seen_title


def main():
    providers = {provider.name: provider for provider in AcademicProviderManager().providers}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=["openalex", *providers, "all"])
    parser.add_argument("--query", default=QUERY, help="Public or synthetic title/excerpt; use the scan's query length.")
    args = parser.parse_args()
    query = clean_search_query(args.query)
    if len(query) < 5:
        parser.error("query must contain at least five characters after normalization")
    if args.provider in ("doaj", "all") and not re.search(r"[^\W_]", query):
        parser.error("DOAJ query must contain at least one word")
    params = {"search": query, "per_page": LIMIT}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    baseline = measure("openalex", OPENALEX_URL, params, {}, baseline_records)
    baseline = summarize(baseline, None) if baseline is not None else None
    targets = list(providers) if args.provider == "all" else [args.provider] if args.provider in providers else []
    failure = baseline is None
    for name in targets:
        provider = providers[name]
        records = measure(name, *provider.request(query, LIMIT), provider.records)
        if records is not None:
            summarize(records, baseline)
        else:
            failure = True
    return int(failure)


if __name__ == "__main__":
    raise SystemExit(main())
