"""Small, metadata-only Academic V4 discovery on public/free endpoints."""

import argparse
import hashlib
import json
import os
import re
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pilot import LICENSES, doi_key, https, normalized, write_csv

TOPICS = {
    "pendidikan": "hasil pembelajaran sekolah",
    "teknologi_informasi": "sistem informasi layanan digital",
    "kesehatan": "kesehatan masyarakat layanan primer",
    "ekonomi": "usaha mikro pendapatan",
    "lingkungan": "pengelolaan sampah kualitas lingkungan",
    "sosial": "partisipasi masyarakat kebijakan publik",
}
PROVIDERS = ("openalex", "doaj", "crossref")
CACHE_SECONDS = 86400
MIN_INTERVAL = 2
MAX_BYTES = 2_000_000
FIELDS = [
    "doi", "title", "publisher", "article_url", "language", "license_hint",
    "license_url_hint", "license_hint_provider", "version_hint", "metadata_sha256", "providers", "topics", "status",
]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_spec(provider, query, limit):
    params = {}
    if provider == "openalex":
        key = os.getenv("OPENALEX_API_KEY", "").strip()
        if not key:
            raise ValueError("missing_free_openalex_key")
        endpoint = "https://api.openalex.org/works"
        params = {"api_key": key, "search": query, "filter": "language:id,type:article", "per-page": limit,
                  "select": "doi,display_name,primary_location,best_oa_location,language"}
    elif provider == "doaj":
        endpoint = "https://doaj.org/api/search/articles/" + quote(query, safe="")
        params = {"pageSize": limit}
    else:
        endpoint = "https://api.crossref.org/works"
        params = {"query.bibliographic": query, "filter": "type:journal-article", "rows": limit}
        if contact := os.getenv("CROSSREF_MAILTO", "").strip():
            params["mailto"] = contact
    return Request(endpoint + "?" + urlencode(params), headers={
        "Accept": "application/json", "User-Agent": "AcademicV4Pilot/1.0 (bounded metadata discovery)",
    })


def mapping(value):
    return value if isinstance(value, dict) else {}


def objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def string(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def license_hint(value):
    value = string(value).lower()
    canonical = value.replace("http://creativecommons.org/", "https://creativecommons.org/", 1)
    for code, url in LICENSES.items():
        if value in {code.lower(), code.lower().replace("-", " ")} or (
            canonical.rstrip("/") == url.rstrip("/") or canonical.startswith(url)
        ):
            return code, url
    return "", ""


def metadata(provider, row):
    if provider == "openalex":
        primary = mapping(row.get("primary_location"))
        location = mapping(row.get("best_oa_location")) or primary
        source = mapping(primary.get("source"))
        return (row.get("doi"), row.get("display_name"), source.get("host_organization_name"),
                location.get("landing_page_url") or primary.get("landing_page_url"), row.get("language"),
                location.get("license_id") or location.get("license"), location.get("version"))
    if provider == "doaj":
        bib = mapping(row.get("bibjson"))
        journal = mapping(bib.get("journal"))
        doi = next((item.get("id") for item in objects(bib.get("identifier"))
                    if string(item.get("type")).lower() == "doi"), None)
        licenses = objects(bib.get("license")) + objects(journal.get("license"))
        lic = next((item.get("url") or item.get("type") for item in licenses
                    if license_hint(item.get("url") or item.get("type"))[0]), None)
        link = next((item.get("url") for item in objects(bib.get("link"))
                     if string(item.get("content_type")).lower() == "html"), None)
        return doi, bib.get("title"), journal.get("publisher"), link, bib.get("language"), lic, None
    titles = row.get("title")
    titles = titles[0] if isinstance(titles, list) and titles else ""
    licenses = objects(row.get("license"))
    lic = next((item for item in licenses if license_hint(item.get("URL"))[0]), {})
    return row.get("DOI"), titles, row.get("publisher"), row.get("URL"), row.get("language"), lic.get("URL"), lic.get("content-version")


def parse_results(provider, payload, topic, limit):
    payload = mapping(payload)
    rows = mapping(payload.get("message")).get("items") if provider == "crossref" else payload.get("results")
    if not isinstance(rows, list) or any(not isinstance(item, dict) for item in rows):
        raise ValueError("invalid_response_shape")
    result = []
    for item in rows[:limit]:
        doi, title, publisher, url, language, lic, version = metadata(provider, item)
        doi, title, url = doi_key(string(doi)), string(title), string(url)
        if not title:
            continue
        if doi and not re.fullmatch(r"10\.[0-9]{4,9}/\S+", doi):
            doi = ""
        if isinstance(language, list):
            if any(string(value).lower() in {"id", "ind", "indonesian", "bahasa indonesia", "id-id"}
                   for value in language):
                language = "id"
            elif any(map(string, language)):
                continue
            else:
                language = ""
        language = string(language).lower()
        if language in {"id", "ind", "indonesian", "bahasa indonesia", "id-id"}:
            language = "id"
        elif language:
            continue
        if not https(url):
            url = f"https://doi.org/{doi}" if doi else ""
        if not url:
            continue
        code, license_url = license_hint(lic)
        result.append(dict(doi=doi, title=title, publisher=string(publisher), article_url=url,
                           language=language or "unknown", license_hint=code, license_url_hint=license_url,
                           license_hint_provider=provider if code else "", version_hint=string(version),
                           providers=provider, topics=topic, status="pending"))
    return result


def consolidate(records):
    records = sorted(records, key=lambda row: (not row["license_hint"], row["language"] != "id", not row["doi"]))
    title_dois = {}
    for row in records:
        if row["doi"]:
            title_dois.setdefault(normalized(row["title"]), set()).add(row["doi"])
    merged = {}
    for record in records:
        row = record.copy()
        title = normalized(row["title"])
        aliases = title_dois.get(title, set())
        # Preserve distinct DOI-bearing articles with generic or colliding titles.
        doi = row["doi"] or (next(iter(aliases)) if len(aliases) == 1 else "")
        key = ("doi", doi) if doi else ("title", title)
        row["doi"] = doi
        if key not in merged:
            merged[key] = row
            continue
        existing = merged[key]
        for field in ("publisher", "article_url"):
            existing[field] = existing[field] or row[field]
        if row["language"] == "id":
            existing["language"] = "id"
        for field in ("providers", "topics"):
            existing[field] = "|".join(sorted(set(existing[field].split("|")) | {row[field]}))
    for row in merged.values():
        row["metadata_sha256"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return sorted(merged.values(), key=lambda row: (not row["license_hint"], row["language"] != "id", row["title"]))


def load_state(path):
    if not path.exists():
        return {"jobs": {}, "cooldowns": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path, state):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(state, file, ensure_ascii=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def retry_after(value, now):
    if value:
        try:
            return max(60, int(value))
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                return max(60, date.timestamp() - now)
            except (ValueError, TypeError, OverflowError):
                pass
    return 60


def discover(args, *, open_request=None):
    jobs = [(provider, topic, TOPICS[topic]) for topic in args.topic for provider in args.provider]
    if args.dry_run:
        return {"dry_run": True, "max_requests": args.max_requests, "jobs": [[p, t] for p, t, _ in jobs]}
    if args.out.exists() or args.failures.exists():
        raise ValueError("Output CSV already exists. Choose new output paths.")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.failures.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(args.cache)
    open_request = open_request or build_opener(NoRedirect()).open
    records, failures = [], []
    sent, hits = 0, 0
    for provider, topic, query in jobs:
        key = f"v1:{provider}:{topic}:{query}:{args.limit}"
        cached = state["jobs"].get(key)
        now = time.time()
        if cached and (args.resume or now - cached["stored_at"] < CACHE_SECONDS):
            records.extend(cached["records"])
            hits += 1
            continue
        if reason := ("cooldown" if state["cooldowns"].get(provider, 0) > now else
                      "request_budget" if sent >= args.max_requests else ""):
            failures.append(dict(provider=provider, topic=topic, error=reason))
            continue
        try:
            request = request_spec(provider, query, args.limit)
        except ValueError:
            failures.append(dict(provider=provider, topic=topic, error="missing_free_openalex_key"))
            continue
        remaining_gap = state.get("last_request_at", 0) + MIN_INTERVAL - time.time()
        if remaining_gap > 0:
            time.sleep(min(remaining_gap, MIN_INTERVAL))
        state["last_request_at"] = time.time()
        save_state(args.cache, state)
        sent += 1
        try:
            with open_request(request, timeout=15) as response:
                body = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError("response_too_large")
            rows = parse_results(provider, json.loads(body), topic, args.limit)
        except HTTPError as error:
            if error.code in {429, 503}:
                now = time.time()
                state["cooldowns"][provider] = now + retry_after(error.headers.get("Retry-After"), now)
                save_state(args.cache, state)
            failures.append(dict(provider=provider, topic=topic, error=f"http_{error.code}"))
            error.close()
        except (URLError, OSError, ValueError) as error:
            failures.append(dict(provider=provider, topic=topic, error=type(error).__name__))
        else:
            state["jobs"][key] = {"stored_at": time.time(), "records": rows}
            save_state(args.cache, state)
            records.extend(rows)
    result = consolidate(records)
    write_csv(args.out, FIELDS, result)
    write_csv(args.failures, ["provider", "topic", "error"], failures)
    return {"requests": sent, "cache_hits": hits, "pending_articles": len(result), "failures": len(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", choices=TOPICS, action="append")
    parser.add_argument("--provider", choices=PROVIDERS, action="append")
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--max-requests", type=int, choices=range(1, 19), default=18)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("work/discovery-cache.json"))
    parser.add_argument("--out", type=Path, default=Path("work/pending.csv"))
    parser.add_argument("--failures", type=Path, default=Path("work/failures.csv"))
    args = parser.parse_args()
    args.topic = list(dict.fromkeys(args.topic or TOPICS))
    args.provider = list(dict.fromkeys(args.provider or PROVIDERS))
    if len({p.resolve() for p in (args.cache, args.out, args.failures)}) != 3:
        parser.error("Output and cache paths must be distinct.")
    try:
        print(json.dumps(discover(args), ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(type(error).__name__)


if __name__ == "__main__":
    main()
