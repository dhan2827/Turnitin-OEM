"""Offline preparation and validation for the human-annotated Academic V4 pilot."""

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

SCHEMA = json.loads(Path(__file__).with_name("schema.json").read_text(encoding="utf-8"))
QUOTAS = SCHEMA["sampling_quota"]
AXES = SCHEMA["annotation_fields"]
BLIND = SCHEMA["blind_fields"]
NOTES = SCHEMA["notes"]
ANNOTATION = [*BLIND, *AXES, *NOTES]
DECISION = ["pair_id", *AXES, *NOTES, "adjudicator"]
GROUPS = ["group_id", "pair_id", "split"]
LICENSES = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
}


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not set(fields) <= set(headers):
            raise ValueError(f"{path.name}: missing or duplicate expected columns")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}: invalid column count on line {reader.line_num}")
            rows.append({key: row[key].strip() for key in fields})
        return rows


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key) or key in result:
            raise ValueError(f"Missing, invalid or duplicate {field}: {key!r}")
        result[key] = row
    return result


def require(row, fields, key):
    missing = [field for field in fields if not row[field]]
    if missing:
        raise ValueError(f"{key}: missing {', '.join(missing)}")


def https(value):
    url = urlsplit(value)
    return url.scheme == "https" and bool(url.hostname) and url.username is None and url.password is None


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def doi_key(value):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.casefold()).strip()


def check_sources(rows):
    sources = indexed(rows, "source_id")
    shared = {}
    for key, row in sources.items():
        require(row, (field for field in SCHEMA["sources"] if field != "doi"), key)
        if row["license"] not in LICENSES or row["license_url"].rstrip("/") != LICENSES[row["license"]].rstrip("/"):
            raise ValueError(f"{key}: license must match an approved Creative Commons URL")
        if row["language"] != "id" or not re.fullmatch(r"[0-9]{4}", row["year"]):
            raise ValueError(f"{key}: expected language id and four-digit year")
        if not all(https(row[field]) for field in ("article_url", "evidence_url")):
            raise ValueError(f"{key}: article and license evidence require HTTPS URLs")
        if not re.fullmatch(r"[0-9a-f]{64}", row["content_sha256"]):
            raise ValueError(f"{key}: expected lowercase SHA256 of the source artifact")
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", row["verified_at"]):
            raise ValueError(f"{key}: verified_at must be YYYY-MM-DD")
        date.fromisoformat(row["verified_at"])
        doi = doi_key(row["doi"])
        if doi and not re.fullmatch(r"10\.[0-9]{4,9}/\S+", doi):
            raise ValueError(f"{key}: invalid DOI")
        for token in (("doi", doi), ("artifact", row["content_sha256"]), ("url", row["article_url"].rstrip("/"))):
            if token[1] and shared.setdefault(token, normalized(row["work_id"])) != normalized(row["work_id"]):
                raise ValueError(f"{key}: same DOI, artifact or URL has inconsistent work_id")
    return sources


def load_dataset(args):
    sources = check_sources(read_csv(args.sources, SCHEMA["sources"]))
    rows = indexed(read_csv(args.pairs, SCHEMA["pairs"]), "pair_id")
    planned, sampled = Counter(), Counter()
    pairs, fingerprints = {}, {}
    for key, row in rows.items():
        category = row["sampling_category"]
        if category not in QUOTAS:
            raise ValueError(f"{key}: invalid sampling_category")
        planned[category] += 1
        required = SCHEMA["pairs"][2:]
        if args.draft and not any(row[field] for field in required):
            continue
        require(row, required, key)
        for side in ("a", "b"):
            if row[f"source_{side}"] not in sources:
                raise ValueError(f"{key}: missing verified source on side {side}")
        signature = tuple(sorted(normalized(row[field]) for field in ("text_a", "text_b")))
        if signature in fingerprints:
            raise ValueError(f"{key}: duplicate or reversed pair of {fingerprints[signature]}")
        fingerprints[signature] = key
        sampled[category] += 1
        pairs[key] = row
    if not args.draft and sampled != QUOTAS:
        raise ValueError(f"Completed sampling counts differ from expected quotas: {dict(sampled)}")
    return sources, pairs, dict(planned), dict(sampled)


def shingles(value):
    tokens = re.findall(r"[^\W_]+", normalized(value))
    return {tuple(tokens[i:i + 5]) for i in range(len(tokens) - 4)} if len(tokens) >= 10 else set()


def group_pairs(sources, pairs):
    parents = {key: key for key in pairs}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def join(a, b):
        left, right = sorted((root(a), root(b)))
        parents[right] = left

    owners, texts = {}, {}
    for key, pair in pairs.items():
        for side in ("a", "b"):
            work = sources[pair[f"source_{side}"]]["work_id"]
            excerpt = normalized(pair[f"text_{side}"])
            for reference in (("work", normalized(work)), ("claim", normalized(pair[f"claim_family_{side}"])),
                              ("excerpt", excerpt)):
                join(key, owners.setdefault(reference, key))
            texts.setdefault(excerpt, (key, shingles(excerpt)))

    # Compare distinct excerpts. Exact repeats have already been grouped.
    near = set()
    for (left, a), (right, b) in combinations(texts.values(), 2):
        if left != right and a and b and len(a & b) / len(a | b) >= 0.8:
            join(left, right)
            near.add(tuple(sorted((left, right))))
    return {key: root(key) for key in pairs}, sorted(near)


def validate_splits(path, groups):
    rows = indexed(read_csv(path, GROUPS), "pair_id")
    if rows.keys() != groups.keys():
        raise ValueError("Split CSV must contain every completed pair exactly once")
    by_group = {}
    for key, row in rows.items():
        group, split = groups[key], row["split"]
        if row["group_id"] != group or split not in SCHEMA["splits"]:
            raise ValueError(f"{key}: wrong group_id or invalid split")
        if by_group.setdefault(group, split) != split:
            raise ValueError(f"Leakage: group {group} spans multiple splits")
    return {"pairs": dict(Counter(row["split"] for row in rows.values())),
            "groups": dict(Counter(by_group.values()))}


def previous_overlap(paths, pairs):
    reports = []
    for path in paths:
        prior = {tuple(sorted(normalized(row[key]) for key in ("text_a", "text_b")))
                 for row in read_csv(path, ("text_a", "text_b"))}
        prior_texts = {text for pair in prior for text in pair if text}
        exact_pairs, shared_excerpts = [], []
        for key, row in pairs.items():
            signature = tuple(sorted(normalized(row[field]) for field in ("text_a", "text_b")))
            if signature in prior:
                exact_pairs.append(key)
            if any(text in prior_texts for text in signature):
                shared_excerpts.append(key)
        reports.append({"file": path.name, "exact_or_reversed_pair_ids": exact_pairs,
                        "shared_excerpt_pair_ids": shared_excerpts})
    return reports


def annotations(path, pairs, *, complete):
    rows = indexed(read_csv(path, ANNOTATION), "pair_id")
    if not rows.keys() <= pairs.keys():
        raise ValueError(f"{path.name}: pair_id absent from source data")
    labeled = {}
    for key, row in rows.items():
        if any(row[field] != pairs[key][field] for field in BLIND[1:]):
            raise ValueError(f"{path.name}: {key} text changed")
        if not any(row[field] for field in AXES):
            continue
        check_labels(row)
        labeled[key] = row
    if complete and labeled.keys() != pairs.keys():
        raise ValueError(f"{path.name}: every pair requires all four human labels")
    return labeled


def check_labels(row):
    for field, allowed in AXES.items():
        if row[field] not in allowed:
            raise ValueError(f"{row['pair_id']}: invalid or missing {field}")
    tags = row["secondary_categories"].split("|") if row["secondary_categories"] else []
    if any(tag.strip() not in QUOTAS for tag in tags):
        raise ValueError(f"{row['pair_id']}: invalid secondary category")


def kappa(observations):
    count = len(observations)
    if not count:
        return {"n": 0, "agreement": None, "kappa": None, "confusion": {}}
    joint = Counter(observations)
    left, right = (Counter(side) for side in zip(*observations))
    observed = sum(n for (a, b), n in joint.items() if a == b) / count
    expected = sum(left[label] * right[label] for label in left) / count**2
    score = (observed - expected) / (1 - expected) if not math.isclose(expected, 1) else None
    return {"n": count, "agreement": observed, "kappa": score,
            "confusion": {f"{a}/{b}": n for (a, b), n in sorted(joint.items())}}


def needs_adjudication(a, b):
    return any(a[field] != b[field] or a[field] in {"uncertain", "unclear"} for field in AXES)


def compare(args, pairs):
    a = annotations(args.a, pairs, complete=args.command == "finalize")
    b = annotations(args.b, pairs, complete=args.command == "finalize")
    shared = sorted(a.keys() & b.keys())
    disputed = [key for key in shared if needs_adjudication(a[key], b[key])]
    if args.command == "agreement":
        report = {field: kappa([(a[key][field], b[key][field]) for key in shared]) for field in AXES}
        if args.queue:
            queue_fields = [*DECISION, *(f"{side}_{field}" for side in ("a", "b") for field in (*AXES, *NOTES))]
            write_csv(args.queue, queue_fields, [
                {"pair_id": key, **{f"{side}_{field}": rows[key][field]
                                   for side, rows in (("a", a), ("b", b)) for field in (*AXES, *NOTES)}}
                for key in disputed
            ])
        return {"labeled_a": len(a), "labeled_b": len(b), "jointly_labeled": len(shared),
                "pending_overlap": len(pairs) - len(shared), "adjudication_needed": len(disputed),
                "agreement_by_axis": report}

    decisions = indexed(read_csv(args.adjudication, DECISION), "pair_id")
    if decisions.keys() != set(disputed):
        raise ValueError("Adjudication must contain every disputed pair exactly once")
    final = []
    for key in shared:
        if key in decisions:
            row = decisions[key]
            check_labels(row)
            require(row, ("adjudicator", "notes"), key)
        else:
            row = {"pair_id": key, **{field: a[key][field] for field in AXES}}
            tags = {tag.strip() for review in (a[key], b[key]) for tag in review["secondary_categories"].split("|")}
            row["secondary_categories"] = "|".join(sorted(tags - {""}))
        # Unresolved human labels stay visible, with an explicit quarantine flag.
        unresolved = any(row[field] in {"uncertain", "unclear"} for field in AXES)
        final.append({**row, "status": "quarantine" if unresolved else "resolved"})
    write_csv(args.out, [*DECISION, "status"], final)
    return {"final": len(final), "adjudicated": len(decisions),
            "quarantined": sum(row["status"] == "quarantine" for row in final),
            "substantive_similarity": dict(Counter(row["substantive_similarity"] for row in final))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "blind", "groups", "agreement", "finalize"):
        command = commands.add_parser(name)
        command.add_argument("--sources", type=Path, required=True)
        command.add_argument("--pairs", type=Path, required=True)
        command.add_argument("--draft", action="store_true", help="Accept a partial pilot; enforce quotas at completion.")
        if name == "blind":
            command.add_argument("--resume", action="store_true")
        if name == "validate":
            command.add_argument("--splits", type=Path)
            command.add_argument("--against", type=Path, action="append", default=[])
        if name in {"blind", "groups", "finalize"}:
            command.add_argument("--out", type=Path, required=True)
        if name in {"agreement", "finalize"}:
            for side in ("a", "b"):
                command.add_argument(f"--{side}", type=Path, required=True)
        if name == "agreement":
            command.add_argument("--queue", type=Path)
        if name == "finalize":
            command.add_argument("--adjudication", type=Path, required=True)
    args = parser.parse_args()
    try:
        sources, pairs, planned, sampled = load_dataset(args)
        groups, near = group_pairs(sources, pairs)
        if args.command == "validate":
            report = {"source_records": len(sources), "planned": planned, "completed": sampled,
                      "groups": len(set(groups.values())), "near_duplicate_pair_ids": near}
            if args.splits:
                report["splits"] = validate_splits(args.splits, groups)
            if args.against:
                report["previous_dataset_overlap"] = previous_overlap(args.against, pairs)
        elif not pairs:
            raise ValueError("No completed pairs available")
        elif args.command == "blind":
            rows = [{field: pairs[key][field] for field in BLIND} for key in sorted(pairs)]
            reused = args.resume and args.out.exists()
            if reused:
                if read_csv(args.out, BLIND) != rows:
                    raise ValueError("Blind worksheet differs from the current candidate pairs")
            else:
                write_csv(args.out, ANNOTATION, rows)
            report = {"blind_pairs": len(pairs), "cache_hit": reused}
        elif args.command == "groups":
            write_csv(args.out, GROUPS, [{"pair_id": key, "group_id": group} for key, group in sorted(groups.items())])
            report = {"groups": len(set(groups.values())), "near_duplicate_pair_ids": near}
        else:
            report = compare(args, pairs)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
