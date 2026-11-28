"""Extract locally acquired, approved sources and assign curated proposals to pilot slots."""

import argparse
import hashlib
import json
import re
from collections import Counter, deque
from pathlib import Path

from pilot import QUOTAS, SCHEMA, check_sources, indexed, normalized, read_csv, require, write_csv

MAX_ARTIFACT_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 40
METHODS = {"verbatim", "human_transform", "ai_assisted"}
PAIR_FIELDS = SCHEMA["pairs"]
PROPOSALS = ["proposal_id", *PAIR_FIELDS[1:], "method_a", "method_b",
             "anchor_a", "anchor_b", "method_notes", "curator"]
EXTRACTION = ["source_id", "content_sha256", "text_sha256"]


def load_sources(path):
    return check_sources(read_csv(path, SCHEMA["sources"]))


def local_artifact(directory, source_id):
    matches = [directory / f"{source_id}{ext}" for ext in (".pdf", ".txt")]
    matches = [file for file in matches if file.is_file()]
    if len(matches) != 1 or matches[0].resolve().parent != directory.resolve():
        raise ValueError(f"{source_id}: expected exactly one local PDF or UTF-8 TXT")
    return matches[0]


def capped_read(path):
    with path.open("rb") as file:
        data = file.read(MAX_ARTIFACT_BYTES + 1)
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError(f"{path.name}: artifact exceeds local size cap")
    return data


def read_text(path, data):
    if path.suffix == ".txt":
        return data.decode("utf-8-sig")
    import pypdf
    from io import BytesIO

    try:
        pdf = pypdf.PdfReader(BytesIO(data))
        if len(pdf.pages) > MAX_PDF_PAGES:
            raise ValueError(f"{path.name}: PDF exceeds local page cap")
        return "\n\n".join(page.extract_text() or "" for page in pdf.pages)
    except pypdf.errors.PyPdfError:
        raise ValueError(f"{path.name}: PDF could not be read") from None


def extract(args):
    sources = load_sources(args.sources)
    if not sources:
        raise ValueError("No manually verified source records")
    prior = {}
    if args.out.exists():
        if not getattr(args, "resume", False):
            raise ValueError("Extraction output already exists. Choose a new directory or use --resume.")
        prior = indexed(read_csv(args.out / "extraction.csv", EXTRACTION), "source_id")
        if not prior.keys() <= sources.keys():
            raise ValueError("Existing extraction includes sources absent from the manifest")
    prepared = {}
    for key, source in sources.items():
        file = local_artifact(args.artifacts, key)
        data = capped_read(file)
        if hashlib.sha256(data).hexdigest() != source["content_sha256"]:
            raise ValueError(f"{key}: file hash differs from the license-verified manifest")
        if key in prior:
            extracted_text(args.out, key, source, prior)
            text = capped_read(args.out / f"{key}.txt")
        else:
            text = read_text(file, data).strip().encode("utf-8")
        if not text:
            raise ValueError(f"{key}: no text layer or text content")
        prepared[key] = text
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, quality, seen = [], [], {}
    for key, text in prepared.items():
        target = args.out / f"{key}.txt"
        if key not in prior:
            with target.open("xb") as file:
                file.write(text)
        manifest.append({"source_id": key, "content_sha256": sources[key]["content_sha256"],
                         "text_sha256": hashlib.sha256(text).hexdigest()})
        plain = normalized(text.decode("utf-8"))
        words = re.findall(r"[^\W\d_]+", plain)
        markers = sum(word in {"yang", "dan", "dengan", "untuk", "pada", "dalam", "oleh", "dari"} for word in words)
        duplicate_of = seen.get(plain, "")
        seen.setdefault(plain, key)
        issues = "|".join(flag for flag, present in (
            ("short_text", len(words) < 100), ("manual_language_check", markers < 5),
            ("replacement_characters", "�" in plain), ("duplicate_text", bool(duplicate_of)),
        ) if present)
        quality.append({"source_id": key, "words": len(words), "id_markers": markers,
                        "duplicate_of": duplicate_of, "review_flags": issues})
    for filename, fields, rows in (
        ("extraction.csv", EXTRACTION, manifest),
        ("quality.csv", list(quality[0]), quality),
    ):
        temporary = args.out / (filename + ".new")
        write_csv(temporary, fields, rows)
        temporary.replace(args.out / filename)
    return {"extracted": len(prepared), "cache_hits": len(prior),
            "quality_reviews": sum(bool(row["review_flags"]) for row in quality)}


def extracted_text(directory, key, source, manifest):
    record = manifest.get(key)
    if not record or source["content_sha256"] != record["content_sha256"]:
        raise ValueError(f"{key}: missing extraction record for the approved source hash")
    file = directory / f"{key}.txt"
    if file.resolve().parent != directory.resolve():
        raise ValueError(f"{key}: invalid extracted path")
    data = capped_read(file)
    if hashlib.sha256(data).hexdigest() != record["text_sha256"]:
        raise ValueError(f"{key}: extracted text differs from the extraction record")
    return normalized(data.decode("utf-8-sig"))


def prepare(args):
    sources = load_sources(args.sources)
    proposals = indexed(read_csv(args.proposals, PROPOSALS), "proposal_id")
    manifest = indexed(read_csv(args.extracted / "extraction.csv", EXTRACTION), "source_id")
    if not proposals:
        raise ValueError("No curated proposals to assign")
    if args.out.exists() or args.provenance.exists() or args.out.resolve() == args.provenance.resolve():
        raise ValueError("Use distinct new paths for pairs and proposal provenance")
    pilot_release = getattr(args, "pilot_release", None)
    if pilot_release:
        from experiment_data import load_release, read_json
        sealed, _ = load_release(pilot_release)
        if (sealed["phase"] != "pilot" or read_json(pilot_release / "release.json") != sealed
                or read_json(pilot_release / "approval.json").get("pilot_annotation_approved") is not True):
            raise ValueError("Expansion needs a sealed pilot with human approval of annotation quality")
        slots = {f"E{index:05d}": {"pair_id": f"E{index:05d}", "sampling_category": row["sampling_category"]}
                 for index, row in enumerate(proposals.values(), 1)}
    else:
        slots = indexed(read_csv(args.slots, PAIR_FIELDS), "pair_id")
        if Counter(row["sampling_category"] for row in slots.values()) != QUOTAS:
            raise ValueError("Slot template does not match the 180-pair quota")
        if any(row["text_a"] or row["text_b"] for row in slots.values()):
            raise ValueError("Use the blank slot template to avoid replacing curated pairs")
    available = {category: deque(key for key, row in slots.items() if row["sampling_category"] == category)
                 for category in QUOTAS}
    fingerprints, text_cache = set(), {}
    source_counts, family_counts, counts = Counter(), Counter(), Counter()
    provenance = []
    for key, record in proposals.items():
        require(record, [*PAIR_FIELDS[1:], "method_a", "method_b", "curator"], key)
        category = record["sampling_category"]
        if not available.get(category):
            raise ValueError(f"{key}: unknown or filled sampling category")
        signature = tuple(sorted(normalized(record[field]) for field in ("text_a", "text_b")))
        if signature in fingerprints:
            raise ValueError(f"{key}: duplicate or reversed proposal")
        fingerprints.add(signature)
        for side in ("a", "b"):
            source = record[f"source_{side}"]
            method = record[f"method_{side}"]
            if source not in sources or method not in METHODS:
                raise ValueError(f"{key}: unverified source or invalid method on side {side}")
            if source not in text_cache:
                text_cache[source] = extracted_text(args.extracted, source, sources[source], manifest)
            if method == "verbatim":
                anchor = record[f"text_{side}"]
            else:
                require(record, (f"anchor_{side}", "method_notes"), key)
                anchor = record[f"anchor_{side}"]
            if normalized(anchor) not in text_cache[source]:
                raise ValueError(f"{key}: excerpt or transformation anchor missing from side {side}")
            source_counts[normalized(sources[source]["work_id"])] += 1
            family_counts[normalized(record[f"claim_family_{side}"])] += 1
        slot = available[category].popleft()
        slots[slot] = {"pair_id": slot, **{field: record[field] for field in PAIR_FIELDS[1:]}}
        provenance.append({"pair_id": slot, **{field: record[field] for field in (
            "proposal_id", "method_a", "method_b", "anchor_a", "anchor_b", "method_notes", "curator",
        )}})
        counts[category] += 1
    write_csv(args.out, PAIR_FIELDS, slots.values())
    write_csv(args.provenance, list(provenance[0]), provenance)
    return {"proposals": len(proposals), "by_category": counts, "works": len(source_counts),
            "claim_families": len(family_counts), "most_used_work_sides": max(source_counts.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract_cmd = commands.add_parser("extract")
    prepare_cmd = commands.add_parser("prepare")
    for command in (extract_cmd, prepare_cmd):
        command.add_argument("--sources", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    extract_cmd.add_argument("--artifacts", type=Path, required=True)
    extract_cmd.add_argument("--resume", action="store_true")
    prepare_cmd.add_argument("--proposals", type=Path, required=True)
    prepare_cmd.add_argument("--pilot-release", type=Path, help="Allow expansion after sealed human-reviewed pilot.")
    prepare_cmd.add_argument("--slots", type=Path, default=Path(__file__).with_name("templates") / "pairs.csv")
    prepare_cmd.add_argument("--extracted", type=Path, required=True)
    prepare_cmd.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(extract(args) if args.command == "extract" else prepare(args), ensure_ascii=False))
    except (OSError, ImportError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
