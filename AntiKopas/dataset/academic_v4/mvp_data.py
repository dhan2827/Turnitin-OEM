"""Build a separate weak-training MVP and a human-scored, verbatim evaluation set."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pilot
from experiment_data import sha, read_json, write_json
from prepare_pairs import EXTRACTION, extracted_text, load_sources
from review_sources import REVIEW_FIELDS

SPLITS = ("train", "dev", "calibration", "holdout")
PLAN = ["source_id", "topic", "claim_family", "split"]
PAIR = [*pilot.SCHEMA["pairs"], "split", "method", "label_origin", "label"]
HUMAN = [*pilot.ANNOTATION, "category"]
FILES = ("sources.csv", "source-plan.csv", "mvp-pairs.csv", "eval-labels.csv", "mvp-approval.json")


def source_plan(args):
    sources = load_sources(args.sources)
    topics = {r["source_id"]: r["topics"].split("|")[0] for r in pilot.read_csv(args.review, [*REVIEW_FIELDS, "topics"])
              if r["status"] == "verified"}
    rows = [{"source_id": key, "topic": topics.get(key, ""), "claim_family": "", "split": ""}
            for key in sources]
    pilot.write_csv(args.out, PLAN, rows)
    return {"sources": len(rows)}


def checked_plan(path, sources):
    plan = pilot.indexed(pilot.read_csv(path, PLAN), "source_id")
    if plan.keys() != sources.keys():
        raise ValueError("Plan must assign each verified source exactly once")
    groups = {}
    for key, row in plan.items():
        pilot.require(row, ("topic", "claim_family", "split"), key)
        if row["split"] not in SPLITS:
            raise ValueError(f"{key}: invalid split")
        for token in (("work", pilot.normalized(sources[key]["work_id"])),
                      ("claim", pilot.normalized(row["claim_family"]))):
            if groups.setdefault(token, row["split"]) != row["split"]:
                raise ValueError(f"{key}: a work or claim family crosses splits")
    if {row["split"] for row in plan.values()} != set(SPLITS):
        raise ValueError("Assign sources across all four splits before generating any pairs")
    return plan


def tokenize(text):
    return set(re.findall(r"[^\W_]+", pilot.normalized(text)))


def overlap(a, b):
    a, b = tokenize(a), tokenize(b)
    return len(a & b) / max(1, len(a | b))


def build_excerpts(sources, plan, directory):
    cache = pilot.indexed(pilot.read_csv(directory / "extraction.csv", EXTRACTION), "source_id")
    items = {}
    for key, source in sorted(sources.items()):
        # Verify integrity using existing author-approved extraction workflow.
        extracted_text(directory, key, source, cache)
        original = (directory / f"{key}.txt").read_text(encoding="utf-8-sig")
        for i, chunk in enumerate(re.split(r"(?<=[.!?])\s+|\n\s*\n", original), 1):
            text = " ".join(chunk.split())
            if 15 <= len(text.split()) <= 85 and len(tokenize(text)) >= 10:
                items[f"{key}.{i}"] = {"source": key, "locator": f"extracted-segment-{i}",
                                      "text": text, **plan[key]}
    return items


def candidate(a, b, *, text_b=None, category="", method="", origin="", label=""):
    return {"sampling_category": category, "source_a": a["source"], "source_b": b["source"],
            "claim_family_a": a["claim_family"], "claim_family_b": b["claim_family"],
            "locator_a": a["locator"], "locator_b": b["locator"], "text_a": a["text"],
            "text_b": b["text"] if text_b is None else text_b, "split": a["split"],
            "method": method, "label_origin": origin, "label": label}


def balanced_excerpts(items, split, rng):
    by_source = defaultdict(list)
    for item in items.values():
        if item["split"] == split:
            by_source[item["source"]].append(item)
    for rows in by_source.values():
        rng.shuffle(rows)
        del rows[40:]
    # Interleave by source so one long journal does not dominate.
    return [rows[n] for n in range(40) for rows in by_source.values() if n < len(rows)]


def weak_pool(excerpts, rng):
    for i, a in enumerate(excerpts):
        yield candidate(a, a, category="exact_copy", method="identity", origin="synthetic", label="1")
        text = a["text"]
        if text.endswith((".", ";", ":")):
            yield candidate(a, a, text_b=text[:-1], category="near_copy",
                            method="remove_terminal_punctuation", origin="synthetic", label="1")
        pool = rng.sample(excerpts, min(30, len(excerpts)))
        same = [b for b in pool if b["topic"] == a["topic"] and b["claim_family"] != a["claim_family"]]
        other = [b for b in pool if b["topic"] != a["topic"]]
        if same:
            b = max(same, key=lambda row: overlap(text, row["text"]))
            if .06 <= overlap(text, b["text"]) < .65:
                yield candidate(a, b, category="same_topic_different_claim", method="different_claim_families",
                                origin="weak_supervision", label="0")
        if other:
            b = min(other, key=lambda row: overlap(text, row["text"]))
            if overlap(text, b["text"]) < .12:
                yield candidate(a, b, category="unrelated", method="different_topics_low_overlap",
                                origin="weak_supervision", label="0")


def batch_pairs(path, items):
    if not path:
        return []
    categories = {"paraphrase_high_overlap": "1", "paraphrase_low_overlap": "1",
                  "contradiction_negation": "0", "different_number_result": "0", "different_population_object": "0",
                  "different_effect_direction": "0", "generic_academic": "0"}
    pairs = []
    for row in read_json(path):
        key = row["anchor_id"]
        a = items[key]
        category = row["category"]
        text = str(row["text_b"]).strip()
        pilot.require({**row, "text_b": text}, ("text_b", "tool_revision", "notes"), key)
        if a["split"] != "train" or category not in categories or len(text) > 2000:
            raise ValueError(f"{key}: AI proposals must refer to a train anchor and supported category")
        if categories[category] == "1" and pilot.normalized(text).rstrip(".!?") == pilot.normalized(a["text"]).rstrip(".!?"):
            raise ValueError(f"{key}: AI paraphrase repeats the original")
        method = f"ai_assisted | {row['tool_revision']} | {row['notes']}"
        pairs.append(candidate(a, a, text_b=text, category=category, method=method,
                               origin="synthetic", label=categories[category]))
    return pairs


def take(rows, limit, seen, *, cap_categories=False):
    counters = Counter()
    output = []
    for row in rows:
        a, b = (pilot.normalized(row[k]) for k in ("text_a", "text_b"))
        signature = tuple(sorted((a, b)))
        if signature in seen or (cap_categories and counters[row["sampling_category"]] >= max(1, limit // 3)):
            continue
        seen.add(signature)
        output.append(row)
        counters[row["sampling_category"]] += 1
        if len(output) == limit:
            break
    return output


def evaluation_pool(items, rng):
    pairs = []
    for a, b in combinations(items[:160], 2):
        if a["source"] == b["source"] or pilot.normalized(a["text"]) == pilot.normalized(b["text"]):
            continue
        similarity = overlap(a["text"], b["text"])
        pairs.append((a, b, similarity))
    rng.shuffle(pairs)
    ranked = iter(sorted(pairs, key=lambda item: -item[2]))
    random_pairs = iter(pairs)
    for _ in range(len(pairs)):
        for pool in (ranked, random_pairs):
            item = next(pool, None)
            if item:
                yield candidate(item[0], item[1], category="unrelated", method="verbatim_blind_sample",
                                origin="human_review_pending")


def generate(args):
    folder = args.folder
    sources = load_sources(folder / "sources.csv")
    plan = checked_plan(folder / "source-plan.csv", sources)
    items = build_excerpts(sources, plan, args.extracted)
    rng = random.Random(42)
    if args.batch_out:
        pilot_rows = [{"anchor_id": key, "text_a": row["text"], "topic": row["topic"]}
                      for key, row in items.items() if row["split"] == "train"]
        write_json(args.batch_out, rng.sample(pilot_rows, min(60, len(pilot_rows))))
        return {"batch_size": min(60, len(pilot_rows))}
    for name in ("mvp-pairs.csv", "eval-labels.csv"):
        if (folder / name).exists():
            raise ValueError("Choose a new run to preserve existing human labels")
    seen = set()
    train = balanced_excerpts(items, "train", rng)
    automatic = list(weak_pool(train, rng))
    rng.shuffle(automatic)
    rows = take(batch_pairs(args.batch_in, items) + automatic, args.target, seen, cap_categories=True)
    dev = balanced_excerpts(items, "dev", rng)
    rows.extend(take(weak_pool(dev, rng), 100, seen, cap_categories=True))
    for split in ("calibration", "holdout"):
        rows.extend(take(evaluation_pool(balanced_excerpts(items, split, rng), rng), args.eval_target // 2, seen))
    for index, row in enumerate(rows, 1):
        row["pair_id"] = f"M{index:05d}"
    pilot.write_csv(folder / "mvp-pairs.csv", PAIR, rows)
    pilot.write_csv(folder / "eval-labels.csv", HUMAN, [
        {field: row[field] for field in pilot.BLIND} for row in rows if row["label_origin"] == "human_review_pending"
    ])
    return {"pairs": Counter(row["split"] for row in rows), "train_categories": Counter(
        row["sampling_category"] for row in rows if row["split"] == "train"
    ), "topics": len({row["topic"] for row in plan.values()})}


def assemble(folder):
    approval = read_json(folder / "mvp-approval.json")
    if not str(approval.get("reviewer") or "").strip() or any(approval.get(key) is not True for key in (
        "source_groups_reviewed", "weak_training_sample_reviewed", "evaluation_labeled_by_human",
        "authorizes_training",
    )):
        raise ValueError("MVP requires explicit human review of provenance, weak training, and evaluation")
    sources = load_sources(folder / "sources.csv")
    plan = checked_plan(folder / "source-plan.csv", sources)
    pairs = pilot.indexed(pilot.read_csv(folder / "mvp-pairs.csv", PAIR), "pair_id")
    human = pilot.indexed(pilot.read_csv(folder / "eval-labels.csv", HUMAN), "pair_id")
    if human.keys() != {key for key, row in pairs.items() if row["split"] in SPLITS[2:]}:
        raise ValueError("Evaluation sheet must contain exactly the reserved evaluation rows")
    excerpts = build_excerpts(sources, plan, folder / "extracted")
    seen = set()
    splits = {split: [] for split in SPLITS}
    for key, row in pairs.items():
        pilot.require(row, ("text_a", "text_b", "locator_a", "locator_b", "method"), key)
        for side in ("a", "b"):
            record = plan[row[f"source_{side}"]]
            if (record["split"], record["claim_family"]) != (row["split"], row[f"claim_family_{side}"]):
                raise ValueError(f"{key}: mismatched source split or claim family")
        signature = tuple(sorted(pilot.normalized(row[field]) for field in ("text_a", "text_b")))
        if signature in seen:
            raise ValueError(f"{key}: duplicate or reversed pair")
        seen.add(signature)
        for side in ("a", "b"):
            index = row[f"locator_{side}"].removeprefix("extracted-segment-")
            anchor = excerpts.get(f"{row[f'source_{side}']}.{index}")
            if not anchor or ((side == "a" or key in human or row["label_origin"] == "weak_supervision")
                              and anchor["text"] != row[f"text_{side}"]):
                raise ValueError(f"{key}: excerpt or anchor differs from the verified source")
        if key in human:
            ratings = human[key]
            if any(ratings[field] != row[field] for field in ("text_a", "text_b")):
                raise ValueError(f"{key}: human evaluation text changed")
            if row["method"] != "verbatim_blind_sample" or row["label"] or row["label_origin"] != "human_review_pending":
                raise ValueError(f"{key}: evaluation needs a verbatim pair with no generated label")
            pilot.check_labels(ratings)
            if ratings["category"] not in pilot.QUOTAS:
                raise ValueError(f"{key}: human evaluation category required")
            if any(ratings[field] in {"uncertain", "unclear"} for field in pilot.AXES):
                continue
            label, category = int(ratings["substantive_similarity"] == "match"), ratings["category"]
            tags = set(ratings["secondary_categories"].split("|")) - {""}
        else:
            if row["label_origin"] not in {"synthetic", "weak_supervision"} or row["label"] not in {"0", "1"}:
                raise ValueError(f"{key}: training and dev need explicit weak label provenance")
            label, category, tags = int(row["label"]), row["sampling_category"], set()
        splits[row["split"]].append({**row, "label": label, "category": category, "tags": sorted({category, *tags})})

    groups, _ = pilot.group_pairs(sources, pairs)
    memberships = {}
    for key, group in groups.items():
        if memberships.setdefault(group, pairs[key]["split"]) != pairs[key]["split"]:
            raise ValueError(f"{key}: duplicate/near-duplicate excerpt connects different splits")
    for split, rows in splits.items():
        if {r["label"] for r in rows} != {0, 1}:
            raise ValueError(f"{split} needs both classes after excluding ambiguous evaluations")
        for row in rows:
            row["group"] = groups[row["pair_id"]]
    for split in SPLITS[:2]:
        if min(Counter(row["label"] for row in splits[split]).values()) < 5:
            raise ValueError(f"{split} needs at least five samples per class for MVP")
    manifest = {"schema": "academic-v4-mvp-1", "phase": "mvp", "holdout_independent": False,
                "separate_human_evaluation": True, "file_sha256": {name: sha(folder / name) for name in FILES},
                "extraction_sha256": sha(folder / "extracted" / "extraction.csv"),
                "resolved": {name: len(rows) for name, rows in splits.items()},
                "below_target": len(splits["train"]) < 600 or sum(len(splits[s]) for s in SPLITS[2:]) < 120}
    return manifest, splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    plan = commands.add_parser("plan")
    for field in ("sources", "review", "out"):
        plan.add_argument("--" + field, type=Path, required=True)
    gen = commands.add_parser("generate")
    seal = commands.add_parser("seal")
    for command in (gen, seal):
        command.add_argument("--folder", type=Path, required=True)
    gen.add_argument("--extracted", type=Path, required=True)
    gen.add_argument("--target", type=int, choices=range(600, 1001), default=800)
    gen.add_argument("--eval-target", type=int, choices=range(120, 181, 2), default=150)
    batch = gen.add_mutually_exclusive_group()
    batch.add_argument("--batch-in", type=Path)
    batch.add_argument("--batch-out", type=Path)
    args = p.parse_args()
    try:
        if args.mode == "seal":
            report, _ = assemble(args.folder)
            destination = args.folder / "mvp-release.json"
            if destination.exists() and read_json(destination) != report:
                raise ValueError("Dataset changed. Start a fresh run to preserve the sealed release.")
            if not destination.exists():
                write_json(destination, report)
        else:
            report = source_plan(args) if args.mode == "plan" else generate(args)
        print(json.dumps(report, ensure_ascii=False))
    except (OSError, ValueError, TypeError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
