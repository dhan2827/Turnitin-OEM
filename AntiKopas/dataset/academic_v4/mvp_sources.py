"""Find bounded publisher-page hints for human license review."""

import argparse
import json
import re
import time
from collections import Counter, defaultdict, deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import Request, build_opener

from collect_sources import NoRedirect, license_hint, load_state, retry_after, save_state
from pilot import https, read_csv, write_csv
from review_sources import REVIEW_FIELDS, public_host, read_candidates, reviews_for

EXTRA = ["topics", "hint_license", "hint_url", "hint_version", "hint_language", "page_doi_hint",
         "page_license_urls", "page_pdf_hint", "page_publisher_hint", "page_version_hint", "page_result"]


class Metadata(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta = defaultdict(list)
        self.licenses = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta":
            name = (attrs.get("name") or attrs.get("property") or "").casefold()
            if value := attrs.get("content"):
                self.meta[name].append(value.strip()[:1000])
        if tag in {"a", "link"}:
            href = attrs.get("href") or ""
            if href and ("license" in (attrs.get("rel") or "").lower().split() or "creativecommons.org/" in href):
                self.licenses.add(href[:1000])


def page_hints(body, url):
    page = Metadata()
    page.feed(body.decode("utf-8", errors="replace"))

    def first(*names):
        return next((page.meta[name][0] for name in names if page.meta[name]), "")

    licenses = sorted({
        link for value in page.licenses | set(page.meta["dc.rights"]) | set(page.meta["dcterms.license"])
        if (link := (license_hint(value)[1] or license_hint(urljoin(url, value))[1]))
    })
    pdf = first("citation_pdf_url")
    pdf = urljoin(url, pdf) if pdf else ""
    year = re.match(r"\d{4}", first("citation_publication_date", "citation_date", "dc.date", "article:published_time"))
    return {"authors": "; ".join(page.meta["citation_author"] or page.meta["dc.creator"]),
            "publisher": first("citation_publisher", "dc.publisher"),
            "year": year[0] if year else "", "page_doi_hint": first("citation_doi", "dc.identifier"),
            "page_license_urls": "|".join(licenses), "page_pdf_hint": pdf if pdf and https(pdf) else "",
            "page_version_hint": first("citation_version", "dc.version", "dcterms.hasversion")}


def prioritize(candidates):
    buckets = defaultdict(deque)
    for key, row in sorted(candidates.items(), key=lambda item: (
        not item[1]["license_hint"], item[1]["language"] != "id", item[0],
    )):
        choices = row["topics"].split("|")
        topic = min(choices, key=lambda name: (len(buckets[name]), name))
        buckets[topic].append((key, row))
    while buckets:
        for topic in list(buckets):
            yield buckets[topic].popleft()
            if not buckets[topic]:
                del buckets[topic]


def run(args, *, opened=None, resolve=None):
    candidates = read_candidates(args.pending)
    reviewed = reviews_for(args.review, candidates)
    if args.dry_run:
        return {"candidates": len(candidates), "license_hints": dict(Counter(
            row["license_hint"] or "missing" for row in candidates.values()
        )), "request_budget": args.budget, "dry_run": True}
    if args.out.exists():
        raise ValueError("Choose a new review output. Existing human decisions stay intact.")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(args.cache)
    opened = opened or build_opener(NoRedirect()).open
    resolve = resolve or public_host
    rows, sent, hits = [], 0, 0
    for key, item in prioritize(candidates):
        row = dict(reviewed.get(key) or {
            **{field: item[field] for field in ("doi", "title", "publisher", "article_url")},
            "candidate_id": key, "status": "needs_manual_review" if item["license_hint"] else "pending",
        })
        row.update(topics=item["topics"], hint_license=item["license_hint"], hint_url=item["license_url_hint"],
                   hint_version=item["version_hint"], hint_language=item["language"])
        url = row.get("article_url", "")
        host = urlsplit(url).hostname
        hints = state["jobs"].get(url)
        result = "pending"
        if row["status"] in {"verified", "rejected"}:
            result = "review_preserved"
        elif hints and time.time() - hints["time"] < 86400:
            row.update({k: v for k, v in hints["hints"].items() if not row.get(k)})
            hits += 1
            result = "cached"
        elif sent < args.budget and state["cooldowns"].get(host, 0) <= time.time():
            try:
                host = resolve(url)
                gap = state.get("last_request_at", 0) + 3 - time.time()
                if gap > 0:
                    time.sleep(min(3, gap))
                state["last_request_at"] = time.time()
                save_state(args.cache, state)
                sent += 1
                req = Request(url, headers={"Accept": "text/html", "User-Agent": "AcademicV4Pilot/1.0"})
                with opened(req, timeout=12) as response:
                    if response.headers.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                        raise ValueError("Not an HTML article page")
                    body = response.read(512001)
                    if len(body) > 512000:
                        raise ValueError("Page exceeds cap")
                found = page_hints(body, url)
                state["jobs"][url] = {"hints": found, "time": time.time()}
                save_state(args.cache, state)
                row.update({k: v for k, v in found.items() if not row.get(k)})
                result = "fetched"
            except HTTPError as error:
                result = f"http_{error.code}"
                if host == "doi.org" and error.code in {301, 302, 303, 307, 308}:
                    # Record a public-looking locator for human review, without following it.
                    try:
                        target = urlsplit(urljoin(url, error.headers.get("Location", "")))
                        if (target.scheme == "https" and target.hostname and target.hostname != host
                                and not target.username and not target.password and target.port in (None, 443)):
                            row["page_publisher_hint"] = urlunsplit((target.scheme, target.netloc, target.path, "", ""))
                            result = "review_publisher_locator"
                    except ValueError:
                        pass
                if result == "review_publisher_locator":
                    state["jobs"][url] = {"hints": {"page_publisher_hint": row["page_publisher_hint"]}, "time": time.time()}
                    save_state(args.cache, state)
                if error.code in {429, 503}:
                    now = time.time()
                    state["cooldowns"][host] = now + retry_after(error.headers.get("Retry-After"), now)
                    save_state(args.cache, state)
                error.close()
            except (OSError, ValueError) as error:
                result = type(error).__name__
        if row["status"] == "pending" and row.get("page_license_urls"):
            row["status"] = "needs_manual_review"
        row["page_result"] = result
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, [*REVIEW_FIELDS, *EXTRA], rows)
    return {"candidates": len(rows), "requests": sent, "cache_hits": hits,
            "page_results": dict(Counter(r["page_result"] for r in rows))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pending", type=Path, required=True)
    p.add_argument("--review", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--budget", type=int, choices=range(0, 61), default=30)
    p.add_argument("--dry-run", action="store_true")
    try:
        print(json.dumps(run(p.parse_args()), ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
