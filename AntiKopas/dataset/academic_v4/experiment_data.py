"""Seal a human-reviewed expanded dataset. A pilot may be validated without authorizing training."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pilot

FILES = ("sources.csv", "pairs.csv", "splits.csv", "final_labels.csv", "approval.json")
PARAPHRASE = {"paraphrase_high_overlap", "paraphrase_low_overlap"}
HARD_NEGATIVE = {
    "same_topic_different_claim", "contradiction_negation", "different_number_result",
    "different_population_object", "different_effect_direction", "generic_academic",
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def categories(row, label):
    return {row["sampling_category"], *(tag.strip() for tag in label["secondary_categories"].split("|") if tag.strip())}


def load_release(folder):
    approval = read_json(folder / "approval.json")
    phase = approval.get("phase")
    if phase not in {"pilot", "expanded"} or not str(approval.get("reviewer") or "").strip():
        raise ValueError("approval.json requires phase and reviewer")
    for field in ("human_labels_reviewed", "provenance_reviewed", "split_groups_reviewed"):
        if approval.get(field) is not True:
            raise ValueError(f"Human reviewer must attest {field}")
    if phase == "expanded" and approval.get("holdout_independent") is not True:
        raise ValueError("An expanded release requires independent holdout attestation")
    sources, pairs, planned, sampled = pilot.load_dataset(SimpleNamespace(
        sources=folder / "sources.csv", pairs=folder / "pairs.csv", draft=phase == "expanded",
    ))
    if sum(planned.values()) != len(pairs):
        raise ValueError("Release contains unfilled slots")
    if phase == "expanded" and len(pairs) <= sum(pilot.QUOTAS.values()):
        raise ValueError("The 180-pair pilot cannot authorize training")
    groups, near = pilot.group_pairs(sources, pairs)
    split_file = folder / "splits.csv"
    split_summary = pilot.validate_splits(split_file, groups)
    splits = {row["pair_id"]: row["split"] for row in pilot.read_csv(split_file, pilot.GROUPS)}
    labels = pilot.indexed(pilot.read_csv(folder / "final_labels.csv", [*pilot.DECISION, "status"]), "pair_id")
    if labels.keys() != pairs.keys():
        raise ValueError("Every candidate requires a final human decision or quarantine")
    records = {split: [] for split in pilot.SCHEMA["splits"]}
    quarantined = 0
    for key, label in labels.items():
        pilot.check_labels(label)
        uncertain = any(label[field] in {"uncertain", "unclear"} for field in pilot.AXES)
        if label["status"] not in {"resolved", "quarantine"} or (uncertain and label["status"] != "quarantine"):
            raise ValueError(f"{key}: an unresolved decision must be quarantined")
        if label["status"] == "quarantine":
            quarantined += 1
            continue
        row = pairs[key]
        tags = categories(row, label)
        records[splits[key]].append({
            "pair_id": key, "text_a": row["text_a"], "text_b": row["text_b"],
            "label": int(label["substantive_similarity"] == "match"), "group": groups[key],
            "category": row["sampling_category"], "tags": sorted(tags),
            "citation_a": label["citation_a"], "citation_b": label["citation_b"],
            "evidence_eligibility": label["evidence_eligibility"],
        })
    if phase == "expanded":
        if any({row["label"] for row in split} != {0, 1} for split in records.values()):
            raise ValueError("Every expanded split needs both resolved classes")
        history = Path(__file__).resolve().parent.parent
        prior_sets = (
            "train.csv", "validation.csv", "test.csv", "academic_real_test.csv", "hard_negative_dataset.csv",
            "academic_v2/academic_train_v2.csv", "academic_v2/academic_validation_v2.csv",
            "academic_v2/academic_test_v2.csv", "academic_v3/train.csv",
        )
        holdout_pairs = {key: row for key, row in pairs.items() if splits[key] == "holdout"}
        overlap = pilot.previous_overlap([history / name for name in prior_sets], holdout_pairs)
        if any(item["shared_excerpt_pair_ids"] for item in overlap):
            raise ValueError("Holdout repeats excerpts from a checked historical dataset")

    manifest = {
        "schema": "academic-v4-release-1", "phase": phase,
        "holdout_independent": approval.get("holdout_independent") is True,
        "file_sha256": {name: sha(folder / name) for name in FILES},
        "split_summary": split_summary, "resolved": {name: len(rows) for name, rows in records.items()},
        "quarantined": quarantined, "near_duplicate_links_reviewed": len(near), "sampling": sampled,
    }
    return manifest, records


def training_release(folder, *, mvp=False, public=False):
    if mvp and public:
        raise ValueError("Select exactly one experiment contract")
    if public:
        from public_data import validated
        manifest, records = validated(folder)
        if read_json(folder / "public-release.json") != manifest:
            raise ValueError("Public dataset release changed since validation")
        return manifest, records
    if mvp:
        from mvp_data import assemble
        manifest, records = assemble(folder)
        if read_json(folder / "mvp-release.json") != manifest:
            raise ValueError("MVP inputs changed since validation")
        return manifest, records
    manifest, records = load_release(folder)
    if manifest["phase"] != "expanded":
        raise ValueError("Only a validated expanded dataset may be used for training or model evaluation")
    if read_json(folder / "release.json") != manifest:
        raise ValueError("Release has changed since validation")
    return manifest, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        manifest, _ = load_release(args.folder)
        output = args.folder / "release.json"
        if not args.dry_run:
            if output.is_file():
                if read_json(output) != manifest:
                    raise ValueError("Use a new release directory after modifying a sealed dataset")
            else:
                write_json(output, manifest)
        print(json.dumps(manifest, indent=2))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
