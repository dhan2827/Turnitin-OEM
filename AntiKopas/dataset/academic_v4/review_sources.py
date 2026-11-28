"""Review an existing pending CSV, then acquire only explicitly approved versions."""

import argparse
import hashlib
import ipaddress
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from collect_sources import NoRedirect, load_state, retry_after, save_state
from pilot import LICENSES, SCHEMA, check_sources, doi_key, indexed, normalized, read_csv, require, write_csv
from prepare_pairs import MAX_ARTIFACT_BYTES, capped_read

CANDIDATE_FIELDS = ("doi", "title", "publisher", "article_url", "language", "license_hint", "license_url_hint",
                    "version_hint", "metadata_sha256", "providers", "topics", "status")
REVIEW_FIELDS = ["candidate_id", "status", *SCHEMA["sources"], "rights_confirmed", "download_url", "review_notes"]
STATUSES = {"verified", "pending", "rejected", "needs_manual_review"}
# A valid placeholder allows schema validation before bytes exist. It is never exported.
PRE_DOWNLOAD_HASH = "0" * 64


def read_candidates(path):
    candidates = {}
    for row in read_csv(path, CANDIDATE_FIELDS):
        require(row, ("title", "article_url"), "candidate")
        key = doi_key(row["doi"]) or normalized(row["article_url"])
        identifier = "A" + hashlib.sha256(key.encode()).hexdigest()[:20]
        candidates.setdefault(identifier, row)
    return candidates


def reviews_for(path, candidates):
    if not path:
        return {}
    reviews = indexed(read_csv(path, REVIEW_FIELDS), "candidate_id")
    if reviews.keys() - candidates.keys():
        raise ValueError("Review contains IDs absent from the pending CSV")
    approved = []
    for key, row in reviews.items():
        if row["status"] not in STATUSES:
            raise ValueError(f"{key}: invalid review status")
        if row["status"] == "rejected":
            require(row, ("review_notes",), key)
        if row["status"] != "verified":
            continue
        require(row, ("review_notes",), key)
        if row["rights_confirmed"] != "yes":
            raise ValueError(f"{key}: reviewer must confirm scope, version and third-party rights")
        candidate_doi = doi_key(candidates[key]["doi"])
        if candidate_doi and doi_key(row["doi"]) != candidate_doi:
            raise ValueError(f"{key}: verified DOI differs from discovery record")
        if row["content_sha256"] == PRE_DOWNLOAD_HASH:
            raise ValueError(f"{key}: invalid artifact hash")
        # Temporary per-source sentinel validates shape without asserting an artifact was fetched.
        placeholder = hashlib.sha256(row["source_id"].encode()).hexdigest()
        approved.append({field: row[field] for field in SCHEMA["sources"]} |
                        {"content_sha256": row["content_sha256"] or placeholder})
    check_sources(approved)
    return reviews


def review(args, candidates, reviews):
    report_fields = [*REVIEW_FIELDS, "hint_license", "hint_url", "hint_version", "hint_language", "topics"]
    output = []
    for key, candidate in sorted(candidates.items(), key=lambda item: (
        item[1]["license_hint"] not in LICENSES, item[1]["language"] != "id", item[1]["title"],
    )):
        record = reviews.get(key) or {
            "candidate_id": key, "status": "needs_manual_review" if candidate["license_hint"] else "pending",
            **{field: candidate[field] for field in ("title", "publisher", "doi", "article_url")},
        }
        output.append({**record, "hint_license": candidate["license_hint"], "hint_url": candidate["license_url_hint"],
                       "hint_version": candidate["version_hint"], "hint_language": candidate["language"],
                       "topics": candidate["topics"]})
    if not args.dry_run:
        write_csv(args.out, report_fields, output)
    return {"candidates": len(output), "statuses": Counter(row["status"] for row in output),
            "license_hints": Counter(row["hint_license"] or "missing" for row in output),
            "topic_hits": Counter(topic for row in output for topic in row["topics"].split("|") if topic),
            "dry_run": args.dry_run}


def public_host(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 443) or parsed.fragment):
        raise ValueError("download_requires_direct_public_https")
    addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("nonpublic_download_address")
    return parsed.hostname.casefold()


def review_identity(row):
    values = [row[key] for key in ("source_id", "work_id", "doi", "version", "license", "evidence_url", "download_url")]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def existing_artifact(directory, row, receipt):
    key = row["source_id"]
    files = [path for ext in (".pdf", ".txt") if (path := directory / (key + ext)).is_file()]
    if not files:
        return None
    if len(files) != 1 or files[0].resolve().parent != directory.resolve():
        raise ValueError("invalid_local_artifact")
    digest = hashlib.sha256(capped_read(files[0])).hexdigest()
    receipt = receipt or {}
    expected = row["content_sha256"] or (receipt.get("sha256") if receipt.get("review") == review_identity(row) else None)
    if digest != expected:
        raise ValueError("local_artifact_hash_not_confirmed")
    return digest


def download(args, reviews, *, open_request=None, resolve_host=None):
    approved = [row for row in reviews.values() if row["status"] == "verified"]
    if args.dry_run:
        return {"dry_run": True, "verified_reviews": len(approved), "max_requests": args.max_requests}
    if not approved:
        raise ValueError("No article version has been approved by a human reviewer")
    if args.out.exists() or args.failures.exists():
        raise ValueError("Choose new manifest and report paths")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    state_path = args.artifacts.parent / "publisher-cache.json"
    state = load_state(state_path)
    receipts = state.setdefault("receipts", {})
    opened = open_request or build_opener(NoRedirect()).open
    resolve = resolve_host or public_host
    records, failures = [], []
    sent = 0
    for row in approved:
        key = row["source_id"]
        try:
            digest = existing_artifact(args.artifacts, row, receipts.get(key))
            if digest is None:
                if not row["download_url"]:
                    raise ValueError("manual_download_required")
                host = resolve(row["download_url"])
                now = time.time()
                if state["cooldowns"].get(host, 0) > now or sent >= args.max_requests:
                    raise ValueError("cooldown" if state["cooldowns"].get(host, 0) > now else "request_budget")
                gap = state.get("last_request_at", 0) + 3 - now
                if gap > 0:
                    time.sleep(min(gap, 3))
                state["last_request_at"] = time.time()
                save_state(state_path, state)
                sent += 1
                req = Request(row["download_url"], headers={"User-Agent": "AcademicV4Pilot/1.0", "Accept": "application/pdf"})
                with opened(req, timeout=20) as response:
                    data = response.read(MAX_ARTIFACT_BYTES + 1)
                if len(data) > MAX_ARTIFACT_BYTES or not data.startswith(b"%PDF-"):
                    raise ValueError("not_a_bounded_pdf")
                digest = hashlib.sha256(data).hexdigest()
                if row["content_sha256"] and digest != row["content_sha256"]:
                    raise ValueError("download_hash_mismatch")
                with (args.artifacts / f"{key}.pdf").open("xb") as file:
                    file.write(data)
                receipts[key] = {"sha256": digest, "review": review_identity(row)}
                save_state(state_path, state)
            records.append({field: row[field] for field in SCHEMA["sources"]} | {"content_sha256": digest})
        except HTTPError as error:
            if error.code in (429, 503):
                now = time.time()
                state["cooldowns"][host] = now + retry_after(error.headers.get("Retry-After"), now)
                save_state(state_path, state)
            failures.append({"source_id": key, "error": f"http_{error.code}"})
            error.close()
        except (OSError, ValueError) as error:
            detail = str(error) if isinstance(error, ValueError) else type(error).__name__
            failures.append({"source_id": key, "error": detail if re.fullmatch(r"[a-z_]+", detail) else "invalid_artifact"})
    check_sources(records)
    write_csv(args.out, SCHEMA["sources"], records)
    write_csv(args.failures, ["source_id", "error"], failures)
    return {"requests": sent, "source_records": len(records), "failures": len(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "download"):
        command = commands.add_parser(name)
        command.add_argument("--pending", type=Path, required=True)
        command.add_argument("--reviews", type=Path, required=name == "download")
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--dry-run", action="store_true")
    command.add_argument("--artifacts", type=Path, required=True)
    command.add_argument("--failures", type=Path, required=True)
    command.add_argument("--max-requests", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    try:
        candidates = read_candidates(args.pending)
        approved = reviews_for(args.reviews, candidates)
        if args.command == "verify":
            report = review(args, candidates, approved)
        else:
            report = download(args, approved)
        print(json.dumps(report, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
