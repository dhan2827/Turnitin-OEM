"""Calibrate on calibration only and evaluate frozen thresholds on the independent holdout."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from experiment_data import HARD_NEGATIVE, PARAPHRASE, read_json, sha, training_release, write_json
from experiment_model import RECIPE, dependencies, git_commit, memory, model_hashes

import numpy as np

BASELINE_THRESHOLD = 2.1285
TARGETS = {"precision": 0.85, "paraphrase_recall": 0.85, "hard_negative_fpr_max": 0.10, "roc_auc": 0.90}
MIN_SUPPORT = {"paraphrases": 200, "hard_negatives": 250, "groups": 20}


def metrics(labels, scores, threshold):
    accepted = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(accepted & positive))
    tn = int(np.count_nonzero(~accepted & ~positive))
    fp = int(np.count_nonzero(accepted & ~positive))
    fn = int(np.count_nonzero(~accepted & positive))

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    return {"threshold": threshold, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn),
            "f1": rate(2 * tp, 2 * tp + fp + fn), "fpr": rate(fp, fp + tn), "fnr": rate(fn, fn + tp)}


def ranking_metrics(labels, scores):
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    last = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    tp = np.cumsum(labels[order])[last]
    positives = int(labels.sum())
    recall = tp / positives
    precision = tp / (last + 1)
    fpr = (last + 1 - tp) / (len(labels) - positives)
    auc = np.sum(np.diff(np.r_[0, fpr]) * (np.r_[0, recall[:-1]] + recall) / 2)
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    return {"roc_auc": float(auc), "average_precision": float(ap)}


def category_masks(rows, labels):
    paraphrase = np.array([bool(PARAPHRASE.intersection(row["tags"])) for row in rows]) & (labels == 1)
    hard = np.array([bool(HARD_NEGATIVE.intersection(row["tags"])) for row in rows]) & (labels == 0)
    return paraphrase, hard


def at_threshold(rows, labels, scores, threshold):
    para, hard = category_masks(rows, labels)
    accepted = scores >= threshold
    return {**metrics(labels, scores, threshold),
            "paraphrase_recall": float(accepted[para].mean()) if para.any() else None,
            "hard_negative_fpr": float(accepted[hard].mean()) if hard.any() else None,
            "support": {"paraphrases": int(para.sum()), "hard_negatives": int(hard.sum()),
                        "groups": len({row["group"] for row in rows})}}


def meets(metrics_row, *, check_auc):
    checks = ((metrics_row.get("precision"), TARGETS["precision"]),
              (metrics_row.get("paraphrase_recall"), TARGETS["paraphrase_recall"]))
    if check_auc:
        checks += ((metrics_row.get("roc_auc"), TARGETS["roc_auc"]),)
    fpr = metrics_row.get("hard_negative_fpr")
    return all(score is not None and score >= floor for score, floor in checks) and (
        fpr is not None and fpr <= TARGETS["hard_negative_fpr_max"]
    )


def choose(rows, labels, scores):
    # Rank once. Each tied score is one possible raw-logit threshold.
    order = np.argsort(-scores, kind="stable")
    rank_labels, rank_scores = labels[order], scores[order]
    para, hard = category_masks(rows, labels)
    last = np.flatnonzero(np.r_[rank_scores[:-1] != rank_scores[1:], True])
    tp = np.cumsum(rank_labels)[last]
    positives = int(labels.sum())
    precision = tp / (last + 1)
    f1 = 2 * tp / ((last + 1) + positives)
    para_recall = np.cumsum(para[order])[last] / max(1, para.sum())
    hard_fpr = np.cumsum(hard[order])[last] / max(1, hard.sum())
    thresholds = rank_scores[last]
    valid = np.flatnonzero((precision >= TARGETS["precision"]) &
                           (para_recall >= TARGETS["paraphrase_recall"]) &
                           (hard_fpr <= TARGETS["hard_negative_fpr_max"]))
    if hard.any() and para.any() and valid.size:
        i = max(valid, key=lambda j: (para_recall[j], f1[j], precision[j], thresholds[j]))
        return float(thresholds[i]), "calibration_targets"
    i = max(range(len(last)), key=lambda j: (f1[j], precision[j], thresholds[j]))
    return float(thresholds[i]), "diagnostic_best_f1"


def model_metrics(rows, scores, threshold):
    labels = np.asarray([row["label"] for row in rows])
    result = at_threshold(rows, labels, scores, threshold)
    result.update(ranking_metrics(labels, scores))
    result["by_category"] = {}
    for tag in sorted({tag for row in rows for tag in row["tags"]}):
        mask = np.array([tag in row["tags"] for row in rows])
        result["by_category"][tag] = metrics(labels[mask], scores[mask], threshold)
    return result


def intervals(rows, scores, threshold):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["group"]].append(index)
    if len(groups) < MIN_SUPPORT["groups"]:
        return {"status": "insufficient_independent_groups", "groups": len(groups)}
    clusters = list(groups.values())
    all_labels = np.asarray([row["label"] for row in rows])
    rng = np.random.default_rng(42)
    keys = ("precision", "recall", "f1", "fpr", "fnr", "paraphrase_recall", "hard_negative_fpr",
            "roc_auc", "average_precision")
    replicates = {key: [] for key in keys}
    for _ in range(300):
        selection = [index for group in rng.integers(0, len(clusters), len(clusters)) for index in clusters[group]]
        labels = all_labels[selection]
        if set(labels) != {0, 1}:
            continue
        sample_scores = scores[selection]
        summary = at_threshold([rows[index] for index in selection], labels, sample_scores, threshold)
        summary.update(ranking_metrics(labels, sample_scores))
        for field in keys:
            if summary[field] is not None:
                replicates[field].append(summary[field])
    return {"status": "group_bootstrap", "groups": len(groups), "confidence": 0.95, "attempts": 300,
            "intervals": {field: {"usable": len(values), "bounds": np.quantile(values, [.025, .975]).tolist()
                                  if len(values) >= 100 else None} for field, values in replicates.items()}}


def artifact(folder, *, baseline=False, base=None, release=None):
    if baseline:
        return {"file_sha256": model_hashes(folder), "max_length": 512, "mode": "legacy-v1", **RECIPE}
    manifest = read_json(folder / "model-manifest.json")
    if any(manifest.get(field) != value for field, value in RECIPE.items()) or manifest.get("max_length") not in {128, 256}:
        raise ValueError("Model activation, label mapping or length differs from the experiment contract")
    if manifest.get("mode") not in {"minilm", "indobert-lora"} or bool(manifest.get("lora")) != (
        manifest["mode"] == "indobert-lora"
    ):
        raise ValueError("Unknown or incompatible candidate mode")
    if manifest.get("release") != release:
        raise ValueError("Candidate was trained on a different sealed release")
    if manifest["file_sha256"] != model_hashes(folder, adapter=bool(manifest.get("lora"))):
        raise ValueError("Candidate weights, config or tokenizer differ from the manifest")
    if manifest.get("lora") and (base is None or manifest["base"]["file_sha256"] != model_hashes(base)):
        raise ValueError("Provide the exact independently verified IndoBERT base for this adapter")
    return manifest


def score_all(folder, info, base, calibration, holdout, device):
    import psutil
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    process = psutil.Process()
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    loader_path = base if info.get("lora") else folder
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(folder.resolve()), **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(loader_path.resolve()), num_labels=1, use_safetensors=True, **kwargs,
    )
    if info.get("lora"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(folder.resolve()), **kwargs)
    model.to(device).eval()
    length = info["max_length"]
    rss = process.memory_info().rss

    def forward(rows):
        encoded = tokenizer([row["text_a"] for row in rows], [row["text_b"] for row in rows],
                            max_length=length, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**encoded).logits
        result = logits.detach().float().cpu().numpy().reshape(-1)
        if len(result) != len(rows) or not np.isfinite(result).all():
            raise ValueError("Expected one finite raw logit per pair")
        return result

    def batches(rows):
        nonlocal rss
        chunks = []
        for start in range(0, len(rows), 4):
            chunks.append(forward(rows[start:start + 4]))
            rss = max(rss, process.memory_info().rss)
        return np.concatenate(chunks)

    val_scores = batches(calibration)
    labels = np.asarray([row["label"] for row in calibration])
    threshold, selection = choose(calibration, labels, val_scores)

    forward(holdout[:1])  # Warm up before latency sampling.
    elapsed = []
    for row in holdout[:24]:
        start = time.perf_counter()
        forward([row])  # Transfer back to CPU synchronizes GPU output.
        elapsed.append((time.perf_counter() - start) * 1000)
        rss = max(rss, process.memory_info().rss)
    test_scores = batches(holdout)
    resources = {"device": device, "dtype": "float32", "latency_pairs": len(elapsed),
                 "single_pair_p50_ms": float(np.percentile(elapsed, 50)),
                 "single_pair_p95_ms": float(np.percentile(elapsed, 95)),
                 "sampled_process_rss_mib": rss / 2**20}
    if device == "cuda":
        resources["gpu"] = memory(torch)
    return val_scores, test_scores, threshold, selection, resources


def evaluate(args):
    release, records = training_release(args.dataset, mvp=args.mvp,
                                        **({"public": True} if getattr(args, "public", False) else {}))
    calibration, holdout = records["calibration"], records["holdout"]
    entries = [(args.v1, True, None)] if args.v1 else []
    entries.extend((folder, False, args.indobert_base) for folder in (args.candidate or ()))
    if not entries:
        raise ValueError("Provide --v1 or at least one --candidate")
    prepared = [(folder, artifact(folder, baseline=legacy, base=base, release=release), base)
                for folder, legacy, base in entries]
    if args.dry_run:
        print(json.dumps({"dry_run": True, "models": [info["mode"] for _, info, _ in prepared],
                          "calibration": len(calibration), "holdout": len(holdout)}))
        return
    if args.out.exists():
        raise ValueError("Evaluation output already exists. Use a new path.")
    reports = []
    for folder, info, base in prepared:
        val, test, threshold, selection, resources = score_all(folder, info, base, calibration, holdout, args.device)
        val_metrics, test_metrics = model_metrics(calibration, val, threshold), model_metrics(holdout, test, threshold)
        package = {"mode": info["mode"], "file_sha256": info["file_sha256"], "max_length": info["max_length"],
                   "model_manifest_sha256": None if info["mode"] == "legacy-v1" else sha(folder / "model-manifest.json"),
                   **RECIPE, "threshold": threshold, "selection": selection, "release": release,
                   "calibration": val_metrics, "holdout": test_metrics, "holdout_ci": intervals(holdout, test, threshold),
                   "resources": resources, "dependencies": dependencies(), "code_commit": git_commit(),
                   "evaluation_script_sha256": sha(Path(__file__))}
        if info["mode"] == "legacy-v1":
            package["production_threshold_reference"] = model_metrics(holdout, test, BASELINE_THRESHOLD)
        package["offline_candidate_pass"] = passing(package)
        reports.append(package)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    comparison = None
    if args.mvp or getattr(args, "public", False):
        v1 = next((row for row in reports if row["mode"] == "legacy-v1"), None)
        new = next((row for row in reports if row["mode"] == "minilm"), None)
        if v1 and new:
            old, new_metrics = v1["holdout"], new["holdout"]
            keys = ("precision", "recall", "f1", "roc_auc", "hard_negative_fpr", "paraphrase_recall")
            comparison = {key: new_metrics[key] - old[key] if None not in (new_metrics[key], old[key]) else None
                          for key in keys}
    output = {"models": reports}
    if args.mvp:
        output["mvp_comparison_delta_vs_recalibrated_v1"] = comparison
    elif getattr(args, "public", False):
        output["public_comparison_delta_vs_recalibrated_v1"] = comparison
        output["benchmark_scope"] = "public_indonesian_pairs_not_academic_validation"
    write_json(args.out, output)
    print(json.dumps({"models": [entry["mode"] for entry in reports], "report": str(args.out)}))


def passing(package):
    return (package["mode"] != "legacy-v1" and package["release"]["holdout_independent"] is True
            and package["selection"] == "calibration_targets" and meets(package["calibration"], check_auc=False)
            and meets(package["holdout"], check_auc=True)
            and all(package["holdout"]["support"].get(key, 0) >= minimum for key, minimum in MIN_SUPPORT.items()))


def check_candidate(args):
    release, _ = training_release(args.dataset)
    info = artifact(args.candidate, base=args.indobert_base, release=release)
    artifact_digest = sha(args.candidate / "model-manifest.json")
    matches = [row for row in read_json(args.report)["models"] if row.get("model_manifest_sha256") == artifact_digest]
    if len(matches) != 1:
        raise ValueError("No matching evaluation for the candidate manifest")
    result = matches[0]
    threshold = result.get("threshold")
    if (any(result.get(field) != value for field, value in RECIPE.items())
            or result.get("file_sha256") != info["file_sha256"] or result.get("release") != release
            or result.get("max_length") != info["max_length"] or result.get("mode") != info["mode"]
            or result.get("dependencies") != dependencies() or result.get("evaluation_script_sha256") != sha(Path(__file__))
            or not isinstance(threshold, (float, int)) or not math.isfinite(threshold)
            or any(result[split].get("threshold") != threshold for split in ("calibration", "holdout"))
            or not passing(result)):
        raise ValueError("Candidate rejected: evaluation, compatibility or support requirements not met")
    print(json.dumps({"offline_candidate": "pass", "threshold": threshold, "deployment_performed": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run, check = (commands.add_parser(name) for name in ("evaluate", "check"))
    for command in (run, check):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--indobert-base", type=Path)
    contract = run.add_mutually_exclusive_group()
    contract.add_argument("--mvp", action="store_true")
    contract.add_argument("--public", action="store_true")
    run.add_argument("--v1", type=Path)
    run.add_argument("--candidate", type=Path, action="append")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--dry-run", action="store_true")
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        evaluate(args) if args.command == "evaluate" else check_candidate(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
