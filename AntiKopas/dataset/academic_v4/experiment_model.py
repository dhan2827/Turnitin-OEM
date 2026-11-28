"""Local checkpoint provenance and an explicitly started VRAM-conscious training experiment."""

import argparse
import json
import os
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from platform import python_version

from experiment_data import read_json, sha, training_release, write_json
from pilot import https

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

RECIPE = {"score_scale": "raw_logit", "activation": "identity", "labels": {"0": "nonmatch", "1": "match"}}


def model_hashes(folder, *, adapter=False):
    config = "adapter_config.json" if adapter else "config.json"
    weights = "adapter_model.safetensors" if adapter else "model.safetensors"
    # Restrict to the formats actually consumed by the local loaders.
    if not (folder / config).is_file() or not (folder / weights).is_file():
        raise ValueError("Expected local config and safetensors weights")
    files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file() and (
        p.suffix in {".json", ".safetensors", ".model"} or p.name in {"vocab.txt", "merges.txt"}
    ) and p.name not in {"run.json", "model-manifest.json"}}
    if not any(name in files for name in ("tokenizer.json", "vocab.txt", "spiece.model", "sentencepiece.bpe.model")):
        raise ValueError("Expected local tokenizer artifacts")
    return files


def approve_base(folder, approval_path):
    metadata = read_json(approval_path)
    for key in ("model_id", "revision", "license", "license_url", "evidence_url", "reviewed_by"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Missing model approval field {key}")
    if not all(https(metadata[key]) for key in ("license_url", "evidence_url")) or metadata.get("rights_confirmed") is not True:
        raise ValueError("Review base model provenance and rights before training")
    if metadata.get("file_sha256") != model_hashes(folder):
        raise ValueError("Local base artifacts differ from the independently verified manifest")
    return metadata


def git_commit():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()


def dependencies():
    packages = ("torch", "transformers", "peft", "accelerate", "numpy", "psutil", "tokenizers", "safetensors")
    return {"python": python_version(), **{name: version(name) for name in packages}}


def memory(torch):
    return {"allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}


def training_plan(args):
    release, records = training_release(args.dataset, mvp=getattr(args, "mvp", False),
                                        **({"public": True} if getattr(args, "public", False) else {}))
    if release["phase"] == "public" and (
        args.mode, args.length, args.microbatch, args.accumulation, args.learning_rate, args.epochs, args.seed, args.fp32
    ) != ("minilm", 128, 1, 8, 2e-5, 3, 42, False):
        raise ValueError("Public MiniLM recipe requires FP16, 128 tokens, batch 1, accumulation 8 and three epochs")
    if release["phase"] == "mvp" and args.mode != "minilm":
        raise ValueError("The MVP path supports MiniLM only")
    approval = approve_base(args.base, args.base_approval)
    train, dev = records["train"], records["dev"]
    if any({row["label"] for row in split} != {0, 1} for split in (train, dev)):
        raise ValueError("Train and dev need resolved examples from both human classes")
    plan = {**RECIPE, "mode": args.mode, "seed": args.seed, "max_length": args.length,
            "microbatch": args.microbatch, "accumulation": args.accumulation,
            "epochs": args.epochs, "lr": args.learning_rate, "fp16": not args.fp32,
            "gradient_checkpointing": True, "early_stopping_patience": 2,
            "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["query", "value"]}
            if args.mode == "indobert-lora" else None,
            "base": approval, "release": release, "code_commit": git_commit(), "dependencies": dependencies(),
            "training_script_sha256": sha(Path(__file__)), "data_script_sha256": sha(Path(__file__).with_name("experiment_data.py"))}
    return plan, train, dev


def train(args):
    plan, train_rows, dev_rows = training_plan(args)
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "train": len(train_rows), "dev": len(dev_rows),
                          "max_length": args.length, "resume": args.resume, "dry_run": True}))
        return
    if not args.run:
        raise ValueError("Training requires explicit --run. Use --dry-run to check inputs.")
    if args.out.exists() and (not args.out.is_dir() or (args.out / "model").exists()):
        raise ValueError("Use a new output directory for another completed experiment")
    if args.out.resolve() in {args.base.resolve(), args.dataset.resolve()}:
        raise ValueError("Training output must be separate from data and base weights")
    resume = None
    if args.resume:
        if read_json(args.out / "run.json") != plan:
            raise ValueError("Resume requires the same approved data, base, code and training parameters")
        checkpoints = [path for path in args.out.glob("checkpoint-*")
                       if re.fullmatch(r"checkpoint-\d+", path.name) and (path / "trainer_state.json").is_file()
                       and (path / "optimizer.pt").is_file() and (path / "scheduler.pt").is_file()]
        if not checkpoints:
            raise ValueError("No complete Trainer checkpoint to resume")
        resume = max(checkpoints, key=lambda path: int(path.name.split("-")[1]))
    elif args.out.exists():
        raise ValueError("Choose a new output directory or use --resume")

    import torch
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Verify the training environment or use a GPU notebook.")
    torch.cuda.reset_peak_memory_stats()
    set_seed(args.seed)
    path = str(args.base.resolve())
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if args.mode == "indobert-lora" and config.model_type != "bert":
        raise ValueError("IndoBERT LoRA recipe expects BERT attention query/value modules")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1, problem_type="multi_label_classification", local_files_only=True,
        trust_remote_code=False, use_safetensors=True,
    )
    if plan["lora"]:
        from peft import LoraConfig, TaskType, get_peft_model
        params = plan["lora"]
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=params["r"],
                               lora_alpha=params["alpha"], lora_dropout=params["dropout"],
                               target_modules=params["target_modules"]))
        model.enable_input_require_grads()

    class PairDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.tokens = tokenizer([r["text_a"] for r in rows], [r["text_b"] for r in rows],
                                    truncation=True, max_length=args.length)
            self.labels = [float(r["label"]) for r in rows]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return {**{key: values[index] for key, values in self.tokens.items()}, "labels": [self.labels[index]]}

    class GpuLog(TrainerCallback):
        def on_log(self, training_args, state, control, logs=None, **kwargs):
            print(json.dumps({"step": state.global_step, **memory(torch)}), flush=True)

    if not resume:
        args.out.mkdir(parents=True)
        write_json(args.out / "run.json", plan)
    settings = TrainingArguments(
        output_dir=str(args.out), eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        per_device_train_batch_size=args.microbatch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulation, eval_accumulation_steps=8,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=plan["fp16"], num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        seed=args.seed, data_seed=args.seed, report_to=[], logging_steps=10, dataloader_num_workers=0,
    )
    try:
        trainer = Trainer(model=model, args=settings, train_dataset=PairDataset(train_rows),
                          eval_dataset=PairDataset(dev_rows), data_collator=DataCollatorWithPadding(tokenizer),
                          processing_class=tokenizer, callbacks=[EarlyStoppingCallback(early_stopping_patience=2), GpuLog()])
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        target = args.out / "model"
        trainer.save_model(str(target))
        tokenizer.save_pretrained(str(target))
        write_json(target / "model-manifest.json", {
            **plan, "file_sha256": model_hashes(target, adapter=bool(plan["lora"])),
            "best_step": trainer.state.best_global_step, "gpu": memory(torch), "threshold": None,
            "deployment_status": "unevaluated",
        })
    except torch.cuda.OutOfMemoryError as error:
        print(json.dumps({"error": "cuda_out_of_memory", **memory(torch)}), file=sys.stderr)
        raise ValueError("Use a new run at length 128/microbatch 1, or resume the same run on a larger GPU.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use --inspect-base PATH to list hashes.")
    if len(sys.argv) == 3 and sys.argv[1] == "--inspect-base":
        try:
            print(json.dumps(model_hashes(Path(sys.argv[2])), indent=2))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    contract = parser.add_mutually_exclusive_group()
    contract.add_argument("--mvp", action="store_true")
    contract.add_argument("--public", action="store_true")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--base-approval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("minilm", "indobert-lora"), required=True)
    parser.add_argument("--length", type=int, choices=(128, 256), default=128)
    parser.add_argument("--microbatch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--accumulation", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--epochs", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--resume", action="store_true")
    execution = parser.add_mutually_exclusive_group(required=True)
    execution.add_argument("--dry-run", action="store_true")
    execution.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.learning_rate < 1:
        parser.error("learning-rate must be in (0, 1)")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
