"""Import local Indonesian public pair datasets for a non-deployable MVP benchmark."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiment_data import read_json, sha, write_json
from pilot import https, normalized

INPUTS = {
    "para_train": "id-paraphrase-detection/id_train.csv",
    "para_test": "id-paraphrase-detection/id_test.csv",
    **{f"nli_{split}": f"indonli/data/indonli/{split}.jsonl" for split in ("train", "val", "test")},
}
SPLITS = ("train", "dev", "calibration", "holdout")
NEGATION = {"tidak", "bukan"}


def tokens(text):
    return re.findall(r"[^\W_]+", normalized(text))


def qualifies_nli(a, b, label):
    """Keep only explicit negation of the same short statement."""
    if label != "c":
        return False
    x, y = sorted((tokens(a), tokens(b)), key=len)
    if len(x) < 5 or len(y) != len(x) + 1 or NEGATION.intersection(x):
        return False
    # Avoid additive/limiting constructions, e.g. 'tidak hanya' or 'bukan sekadar'.
    if any(t in {"hanya", "saja", "sekadar", "selalu", "semua", "mungkin"} for t in y):
        return False
    positions = [i for i, word in enumerate(y) if word in NEGATION]
    return len(positions) == 1 and 0 < positions[0] < len(y) - 1 and y[:positions[0]] + y[positions[0] + 1:] == x


def quality(a, b):
    return all(3 <= len(tokens(text)) <= 150 and len(text) <= 1200 for text in (a, b))


def read_inputs(root):
    rows, stats, inventory = [], {}, {}
    for name, relative in INPUTS.items():
        path = root / relative
        counts = Counter()
        inventory[name] = {"path": relative, "sha256": sha(path)}
        with path.open(encoding="utf-8-sig", newline="") as file:
            nli = name.startswith("nli_")
            fields = ("pair_id", "premise_id", "premise", "hypothesis", "label") if nli else (
                "sentence1", "sentence2", "label")
            if nli:
                raw_rows = (json.loads(line) for line in file if line.strip())
            else:
                raw_rows = csv.DictReader(file)
                if not set(fields) <= set(raw_rows.fieldnames or ()):
                    raise ValueError(f"{name}: unexpected CSV columns")
            for index, row in enumerate(raw_rows, 1):
                if not isinstance(row, dict) or any(key not in row or row[key] is None for key in fields):
                    raise ValueError(f"{name}:{index}: invalid row shape")
                a, b = (row[key] for key in fields[-3:-1])
                label = str(row["label"]).strip().lower()
                if not isinstance(a, str) or not isinstance(b, str) or label not in ({"e", "c", "n"} if nli else {"0", "1"}):
                    raise ValueError(f"{name}:{index}: invalid text or label")
                if nli and any(not str(row[key]).strip() for key in fields[:2]):
                    raise ValueError(f"{name}:{index}: missing NLI identifiers")
                counts["read"] += 1
                counts[f"label_{label}"] += 1
                key = tuple(sorted((normalized(a), normalized(b))))
                if not all(key):
                    counts["empty_text"] += 1
                    continue
                eligible = quality(a, b) and (nli or label == "1" or key[0] != key[1])
                if not eligible:
                    counts["quality_excluded"] += 1
                if nli and qualifies_nli(a, b, label) and eligible:
                    counts["selective_negation"] += 1
                rows.append({"source_split": name, "row_id": str(row["pair_id"]) if nli else str(index),
                             "premise_id": str(row["premise_id"]) if nli else "",
                             "original_label": label, "text_a": a.strip(), "text_b": b.strip(), "key": key,
                             "eligible": eligible, "aux": nli and eligible and qualifies_nli(a, b, label)})
        if sha(path) != inventory[name]["sha256"]:
            raise ValueError(f"{name}: input changed while reading")
        stats[name] = dict(counts)
    return rows, stats, inventory


class Groups:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        left, right = sorted((self.root(a), self.root(b)))
        self.parent[right] = left


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def jaccard(a, b):
    a, b = set(tokens(a)), set(tokens(b))
    return len(a & b) / max(1, len(a | b))


def prepare_rows(rows, target):
    grouping = Groups()
    native_labels = defaultdict(set)
    for row in rows:
        left, right = (f"text:{value}" for value in row["key"])
        grouping.join(left, right)
        if row["premise_id"]:
            grouping.join(left, f"premise:{row['premise_id']}")
        else:
            native_labels[row["key"]].add(row["original_label"])
    roots = [grouping.root(f"text:{row['key'][0]}") for row in rows]
    test_groups = {root for row, root in zip(rows, roots) if row["source_split"] == "para_test"}
    reserved_nli_groups = {root for row, root in zip(rows, roots) if row["source_split"] in {"nli_val", "nli_test"}}
    native_keys, auxiliary = set(), []
    partitions = {split: [] for split in SPLITS}
    exclusions = Counter()
    # Resolve duplicate native pairs in favor of the original test row.
    order = sorted(zip(rows, roots), key=lambda item: item[0]["source_split"] != "para_test")
    for row, root in order:
        source, key = row["source_split"], row["key"]
        group = digest(root)
        if not row["eligible"]:
            continue
        if source.startswith("nli_"):
            if source == "nli_train" and row["aux"] and key not in native_labels and root not in test_groups | reserved_nli_groups:
                auxiliary.append((row, group))
            continue
        if len(native_labels[key]) != 1:
            exclusions["conflicting_native_labels"] += 1
            continue
        if source == "para_train" and root in test_groups:
            exclusions["train_connected_to_original_test"] += 1
            continue
        if key in native_keys:
            exclusions["duplicate_native_pair"] += 1
            continue
        native_keys.add(key)
        bucket = int(group[:8], 16) % 100
        split = "holdout" if source == "para_test" else "dev" if bucket < 15 else "calibration" if bucket < 30 else "train"
        label = int(row["original_label"])
        category = ("paraphrase_high_overlap" if jaccard(*key) >= .45 else "paraphrase_low_overlap") if label else (
            "same_topic_different_claim" if jaccard(*key) >= .45 else "unrelated")
        partitions[split].append(export_row(row, group, label, category))
    # Components assigned to native calibration/dev cannot enter auxiliary training.
    blocked = {row["group"] for split in ("dev", "calibration", "holdout") for row in partitions[split]}
    selected = []
    for row, group in sorted(auxiliary, key=lambda item: digest("|".join(item[0]["key"]))):
        if row["key"] in native_keys or group in blocked:
            continue
        native_keys.add(row["key"])
        selected.append(export_row(row, group, 0, "contradiction_negation"))
    native_train = partitions["train"]
    if not native_train:
        selected = []
    else:
        selected = selected[:min(target // 5, len(native_train) // 4)]
    native_train.sort(key=lambda row: digest(row["pair_id"]))
    partitions["train"] = native_train[:target - len(selected)] + selected
    return partitions, dict(exclusions)


def export_row(row, group, label, category):
    return {key: row[key] for key in ("text_a", "text_b", "premise_id", "source_split", "original_label")} | {
        "pair_id": f"{row['source_split']}:{row['row_id']}", "group": group, "label": label,
        "category": category, "tags": [category],
        "label_origin": "indonli_selective_negation_heuristic" if row["source_split"].startswith("nli_") else "native_paraphrase",
    }


def fingerprint(root, target):
    rows, stats, inventory = read_inputs(root)
    splits, excluded = prepare_rows(rows, target)
    manifest = {"schema": "academic-v4-public-1", "phase": "public", "holdout_independent": False,
                "benchmark_scope": "public_indonesian_pairs", "local_input_root": str(root.resolve()),
                "inputs": inventory, "importer_sha256": sha(Path(__file__)), "input_counts": stats,
                "excluded": excluded, "target_train": target,
                "resolved": {name: len(items) for name, items in splits.items()},
                "labels": {name: dict(Counter(str(row["label"]) for row in items)) for name, items in splits.items()},
                "training_below_3000": len(splits["train"]) < 3000}
    return manifest, splits


def review_licenses(folder, manifest):
    approval = read_json(folder / "public-approval.json")
    if not str(approval.get("reviewer") or "").strip() or approval.get("authorizes_experiment") is not True:
        raise ValueError("Human approval is required for the public dataset experiment")
    for name, prefix in (("id_paraphrase", "para_"), ("indonli", "nli_")):
        decision = approval.get("datasets", {}).get(name, {})
        for key in ("source_url", "license_evidence_url", "revision", "license"):
            if not isinstance(decision.get(key), str) or not decision[key].strip():
                raise ValueError(f"{name}: missing {key}")
        if not all(https(decision[field]) for field in ("source_url", "license_evidence_url")):
            raise ValueError(f"{name}: require HTTPS provenance and license evidence")
        if decision.get("original_data_rights_reviewed") is not True:
            raise ValueError(f"{name}: review original and derivative dataset rights")
        expected = {key: item["sha256"] for key, item in manifest["inputs"].items() if key.startswith(prefix)}
        if decision.get("input_sha256") != expected:
            raise ValueError(f"{name}: approval hashes differ from local inputs")
    return {"approval_sha256": sha(folder / "public-approval.json"), "provenance": approval["datasets"]}


def validated(folder):
    prepared = read_json(folder / "public-prepared.json")
    manifest, splits = fingerprint(Path(prepared["local_input_root"]), prepared["target_train"])
    if prepared != manifest:
        raise ValueError("Sources or importer changed since preparation")
    for name, rows in splits.items():
        if len({row["pair_id"] for row in rows}) != len(rows):
            raise ValueError(f"{name}: duplicate pair identifiers")
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"{name}: both classes required after leakage removal")
    return manifest | review_licenses(folder, manifest), splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare", "validate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--folder", type=Path, required=True)
        cmd.add_argument("--dry-run", action="store_true")
        if name != "validate":
            cmd.add_argument("--input", type=Path, required=True)
            cmd.add_argument("--target", type=int, choices=range(3000, 5001), default=4000)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            manifest, _ = validated(args.folder)
            output = args.folder / "public-release.json"
        else:
            manifest, _ = fingerprint(args.input, args.target)
            output = args.folder / "public-prepared.json"
        if args.command != "inspect" and not args.dry_run:
            if output.exists():
                if read_json(output) != manifest:
                    raise ValueError("Use a new run directory after changing inputs or approval")
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                write_json(output, manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
