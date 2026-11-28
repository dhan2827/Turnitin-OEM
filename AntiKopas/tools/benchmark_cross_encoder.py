"""Offline pair diagnostics. Fit raw-logit thresholds on calibration only."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path

# Affect only this diagnostic process. Never load a checkpoint from the Hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "academic_v2"
BASELINE_THRESHOLD = 2.1285
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"text_a", "text_b", "label"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name} requires text_a, text_b and label.")
        rows = []
        for line, row in enumerate(reader, start=2):
            a, b, label = (str(row.get(key) or "").strip() for key in ("text_a", "text_b", "label"))
            if not a or not b or label not in {"0", "1"}:
                raise ValueError(f"Invalid pair or label at {path.name}:{line}.")
            category = row.get("jenis_pasangan") or row.get("category") or "uncategorized"
            rows.append((a, b, int(label), category.strip()))
    if {row[2] for row in rows} != {0, 1}:
        raise ValueError(f"{path.name} must contain both labels.")
    return rows


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def norm(text):
    return " ".join(text.casefold().split())


def pair_keys(rows):
    return {tuple(sorted((norm(a), norm(b)))) for a, b, _, _ in rows}


def checkpoint_info(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    st_config = path / "config_sentence_transformers.json"
    st = json.loads(st_config.read_text(encoding="utf-8")) if st_config.is_file() else {}
    tokenizer_config = path / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_config.read_text(encoding="utf-8")) if tokenizer_config.is_file() else {}
    card = path / "README.md"
    base_model = None
    if card.is_file():
        with card.open(encoding="utf-8") as file:
            if file.readline().strip() == "---":
                for line in file:
                    if line.strip() == "---":
                        break
                    if line.startswith("base_model:"):
                        base_model = line.partition(":")[2].strip()
    files = {
        file.name: digest(file)
        for file in sorted(path.iterdir())
        if file.is_file() and (
            file.suffix in {".safetensors", ".bin", ".model", ".tiktoken"}
            or file.name in {"README.md", "vocab.txt", "vocab.json", "merges.txt"}
            or file.suffix == ".json"
        )
    }
    return {
        "path": str(path),
        "sha256": files,
        "declared_base_model": base_model,
        "model": {key: config[key] for key in (
            "_name_or_path", "model_type", "architectures", "id2label", "label2id",
            "problem_type", "max_position_embeddings",
        ) if key in config},
        "saved_activation": st.get("activation_fn") or config.get("sbert_ce_default_activation_function"),
        "tokenizer": {key: tokenizer[key] for key in ("tokenizer_class", "model_max_length") if key in tokenizer},
    }


def metrics(labels, scores, threshold):
    positive = labels == 1
    accepted = scores >= threshold
    tp = int(np.count_nonzero(positive & accepted))
    tn = int(np.count_nonzero(~positive & ~accepted))
    fp = int(np.count_nonzero(~positive & accepted))
    fn = int(np.count_nonzero(positive & ~accepted))
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "threshold": threshold, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "fpr": ratio(fp, fp + tn), "fnr": ratio(fn, fn + tp),
    }


def calibrate(labels, scores, min_precision):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    points = [(float(t), float(p), float(r)) for t, p, r in zip(thresholds, precision, recall)]
    best = max(points, key=lambda point: (
        2 * point[1] * point[2] / (point[1] + point[2]) if point[1] + point[2] else 0,
        point[1], point[0],
    ))
    eligible = [point for point in points if point[1] >= min_precision and point[2] > 0]
    recall_at_precision = max(eligible, key=lambda point: (point[2], point[1], point[0])) if eligible else None
    chosen = {"baseline": BASELINE_THRESHOLD, "best_f1": best[0]}
    if recall_at_precision:
        chosen["precision_floor"] = recall_at_precision[0]
    return chosen, len(points)


def score_split(model, rows):
    pairs = [(a, b) for a, b, _, _ in rows]
    labels = np.array([label for _, _, label, _ in rows])
    scores = np.asarray(model.predict(
        pairs, batch_size=16, activation_fn=torch.nn.Identity(), apply_softmax=False, show_progress_bar=False,
    )).reshape(-1)
    if scores.size != labels.size or not np.isfinite(scores).all():
        raise ValueError("Expected exactly one finite score per pair.")
    return labels, scores


def activation_check(model, rows, raw):
    pairs = [(a, b) for a, b, _, _ in rows[:16]]
    kwargs = {"batch_size": 16, "show_progress_bar": False}
    default = np.asarray(model.predict(pairs, **kwargs)).reshape(-1)
    sigmoid = np.asarray(model.predict(pairs, activation_fn=torch.nn.Sigmoid(), **kwargs)).reshape(-1)
    softmax = np.asarray(model.predict(pairs, activation_fn=torch.nn.Identity(), apply_softmax=True, **kwargs)).reshape(-1)
    return {
        "default_class": type(model.activation_fn).__name__,
        "max_abs_default_minus_raw": float(np.max(np.abs(default - raw[:len(pairs)]))),
        "sigmoid_min": float(sigmoid.min()), "sigmoid_max": float(sigmoid.max()),
        "softmax_min": float(softmax.min()), "softmax_max": float(softmax.max()),
        "max_abs_apply_softmax_minus_raw": float(np.max(np.abs(softmax - raw[:len(pairs)]))),
        "baseline_on_sigmoid_scale": float(torch.sigmoid(torch.tensor(BASELINE_THRESHOLD, dtype=torch.float64))),
    }


def summarize(rows, labels, scores, chosen, token_lengths, max_length):
    percentiles = (0, 5, 25, 50, 75, 95, 100)
    categories = np.array([category for _, _, _, category in rows])
    return {
        "pairs": len(rows), "pairs_over_token_limit": int(np.count_nonzero(token_lengths > max_length)),
        "max_pair_tokens": int(token_lengths.max()), "category_counts": dict(sorted(Counter(categories).items())),
        "roc_auc": float(roc_auc_score(labels, scores)), "average_precision": float(average_precision_score(labels, scores)),
        "score_percentiles": {
            str(label): dict(zip(map(str, percentiles), np.percentile(scores[labels == label], percentiles).tolist()))
            for label in (0, 1)
        },
        "metrics": {name: metrics(labels, scores, threshold) for name, threshold in chosen.items()},
        "by_category": {
            category: {name: metrics(labels[categories == category], scores[categories == category], threshold)
                       for name, threshold in chosen.items()}
            for category in sorted(set(categories))
        },
    }


def run_checkpoint(path, calibration, evaluation, floor):
    result = checkpoint_info(path)
    result["runs"] = {}
    for length in (256, 512):
        model = CrossEncoder(str(path), max_length=length, device="cpu", local_files_only=True, trust_remote_code=False)
        if model.num_labels != 1:
            raise ValueError(f"{path.name} has {model.num_labels} labels. Benchmark requires a one-logit model.")

        def token_counts(rows):
            return np.array([len(ids) for ids in model.tokenizer(
                [r[0] for r in rows], [r[1] for r in rows], truncation=False, verbose=False,
            )["input_ids"]])

        val_labels, val_scores = score_split(model, calibration)
        chosen, sweep_size = calibrate(val_labels, val_scores, floor)
        run = {
            "sweep_size_calibration_only": sweep_size, "min_calibration_precision": floor,
            "activation_check": activation_check(model, calibration, val_scores),
            "calibration": summarize(calibration, val_labels, val_scores, chosen, token_counts(calibration), length),
        }
        if evaluation:
            test_labels, test_scores = score_split(model, evaluation)
            run["evaluation"] = summarize(evaluation, test_labels, test_scores, chosen, token_counts(evaluation), length)
        result["runs"][str(length)] = run
        del model
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", help="Local checkpoint folder. Repeat to compare.")
    parser.add_argument("--calibration", type=Path, default=DATA / "academic_validation_v2.csv")
    parser.add_argument("--evaluation", type=Path, default=DATA / "academic_test_v2.csv")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--min-precision", type=float, default=0.85)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.min_precision <= 1 or args.threads < 1:
        parser.error("min-precision must be in (0, 1] and threads must be positive.")
    torch.set_num_threads(args.threads)
    try:
        calibration = read_pairs(args.calibration)
        evaluation = None if args.calibration_only else read_pairs(args.evaluation)
        if evaluation and pair_keys(calibration) & pair_keys(evaluation):
            parser.error("Calibration and evaluation contain identical or reversed pairs.")
        paths = args.checkpoint or sorted(
            path.parent for path in (ROOT / "models").rglob("config.json")
            if any((path.parent / name).is_file() for name in WEIGHTS)
        )
        if not paths:
            parser.error("No local checkpoints available.")
        for path in paths:
            if not path.is_dir() or not (path / "config.json").is_file() or not any(
                (path / name).is_file() for name in WEIGHTS
            ):
                parser.error(f"Checkpoint has no local config or supported weights: {path}")
        report = {
            "versions": {name: version(name) for name in ("sentence-transformers", "transformers", "torch", "scikit-learn")},
            "device": "cpu",
            "threads": args.threads,
            "label_mapping": {"0": "negative", "1": "positive"},
            "calibration": {"file": args.calibration.name, "sha256": digest(args.calibration)},
            "evaluation": {"file": args.evaluation.name, "sha256": digest(args.evaluation),
                           "independent_holdout_verified": False} if evaluation else None,
            "checkpoints": [run_checkpoint(path.resolve(), calibration, evaluation, args.min_precision) for path in paths],
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
