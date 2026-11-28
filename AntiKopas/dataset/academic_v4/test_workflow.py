import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import experiment_data as data
import experiment_eval as evaluate
import experiment_model as train
import pilot
import review_sources as sources


def source_row(n):
    return dict(source_id=f"S{n}", work_id=f"W{n}", title=f"Fixture {n}", authors="Contoh", year="2025",
                language="id", publisher="Fixture", doi=f"10.1234/{n}",
                article_url=f"https://example.org/article/{n}", version="vor",
                content_sha256=f"{n:064x}", license="CC-BY-4.0", license_url=pilot.LICENSES["CC-BY-4.0"],
                evidence_url=f"https://example.org/article/{n}#license", evidence_excerpt="License fixture",
                verified_by="reviewer", verified_at="2026-11-28")


class SourceReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.row = source_row(1)
        self.pending = self.root / "pending.csv"
        pilot.write_csv(self.pending, sources.CANDIDATE_FIELDS, [dict(
            doi=self.row["doi"], title=self.row["title"], article_url=self.row["article_url"],
            license_hint="CC-BY-4.0", language="id", topics="pendidikan", status="pending",
        )])
        self.candidates = sources.read_candidates(self.pending)
        self.key = next(iter(self.candidates))
        self.review = self.root / "review.csv"
        self.args = SimpleNamespace(dry_run=False, out=self.root / "sources.csv",
                                    failures=self.root / "errors.csv", artifacts=self.root / "artifacts",
                                    max_requests=1)

    def test_hint_only_remains_pending_human_review(self):
        report = sources.review(SimpleNamespace(dry_run=True), self.candidates, {})
        self.assertEqual(report["statuses"], {"needs_manual_review": 1})
        opened = Mock()
        with self.assertRaisesRegex(ValueError, "No article version"):
            sources.download(self.args, {}, open_request=opened)
        opened.assert_not_called()

    def test_doi_and_explicit_rights_are_required(self):
        pilot.write_csv(self.review, sources.REVIEW_FIELDS, [self.row | {
            "candidate_id": self.key, "status": "verified", "rights_confirmed": "no", "review_notes": "Fixture",
        }])
        with self.assertRaisesRegex(ValueError, "reviewer must confirm"):
            sources.reviews_for(self.review, self.candidates)

    def test_verified_download_hash_and_resume_bind_article_version(self):
        pilot.write_csv(self.review, sources.REVIEW_FIELDS, [self.row | {
            "candidate_id": self.key, "status": "verified", "rights_confirmed": "yes",
            "review_notes": "Fixture", "content_sha256": "", "download_url": "https://example.org/article/1.pdf",
        }])
        reviews = sources.reviews_for(self.review, self.candidates)
        body = b"%PDF-1.7\nSynthetic acquisition fixture"
        opened = Mock(return_value=io.BytesIO(body))
        resolve = Mock(return_value="example.org")
        self.assertEqual(sources.download(self.args, reviews, open_request=opened, resolve_host=resolve)["requests"], 1)
        self.assertEqual(pilot.read_csv(self.args.out, ["content_sha256"])[0]["content_sha256"],
                         hashlib.sha256(body).hexdigest())
        self.args.out, self.args.failures = self.root / "resume.csv", self.root / "resume-errors.csv"
        self.assertEqual(sources.download(self.args, reviews, open_request=opened)["requests"], 0)
        self.args.out, self.args.failures = self.root / "changed.csv", self.root / "changed-errors.csv"
        reviews[self.key]["version"] = "accepted-manuscript"
        report = sources.download(self.args, reviews, open_request=opened)
        self.assertEqual((report["source_records"], report["failures"]), (0, 1))
        opened.assert_called_once()

    def test_private_download_address_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonpublic"):
            sources.public_host("https://127.0.0.1/article.pdf")


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def expanded_release(self):
        work = self.root
        source_rows = [source_row(i) for i in range(1, 5)]
        pilot.write_csv(work / "sources.csv", pilot.SCHEMA["sources"], source_rows)
        pairs, labels, splits = [], [], []
        for i, split in enumerate(pilot.SCHEMA["splits"], 1):
            group = f"P{i}001"
            for j in range(1, 47):
                key = f"P{i}{j:03}"
                positive = j % 2 == 0
                pairs.append(dict(
                    pair_id=key, sampling_category="paraphrase_low_overlap" if positive else "contradiction_negation",
                    source_a=f"S{i}", source_b=f"S{i}", claim_family_a=f"F{i}", claim_family_b=f"F{i}",
                    locator_a="p1", locator_b="p2", text_a=f"Fixture red a {i} {j}", text_b=f"Fixture blue b {i} {j}",
                ))
                labels.append(dict(pair_id=key, substantive_similarity="match" if positive else "nonmatch",
                                   citation_a="absent", citation_b="absent", evidence_eligibility="eligible",
                                   status="resolved"))
                splits.append(dict(group_id=group, pair_id=key, split=split))
        pilot.write_csv(work / "pairs.csv", pilot.SCHEMA["pairs"], pairs)
        pilot.write_csv(work / "final_labels.csv", [*pilot.DECISION, "status"], labels)
        pilot.write_csv(work / "splits.csv", pilot.GROUPS, splits)
        data.write_json(work / "approval.json", {
            "phase": "expanded", "reviewer": "fixture", "human_labels_reviewed": True,
            "provenance_reviewed": True, "split_groups_reviewed": True, "holdout_independent": True,
        })
        sealed, _ = data.load_release(work)
        data.write_json(work / "release.json", sealed)
        return sealed

    def test_release_reload_requires_integrity(self):
        self.expanded_release()
        _, rows = data.training_release(self.root)
        self.assertEqual(len(rows["holdout"]), 46)
        with (self.root / "pairs.csv").open("a", encoding="utf-8") as file:
            file.write("\n")
        with self.assertRaisesRegex(ValueError, "changed since validation"):
            data.training_release(self.root)

    def test_training_refuses_unvalidated_data_before_base_loading(self):
        with patch.object(train, "approve_base") as loader, self.assertRaises(OSError):
            train.training_plan(SimpleNamespace(dataset=self.root))
        loader.assert_not_called()

    def test_training_rejects_pilot_and_dry_run_has_no_training_side_effect(self):
        with patch.object(data, "load_release", return_value=({"phase": "pilot"}, {})):
            with self.assertRaisesRegex(ValueError, "Only a validated expanded"):
                data.training_release(self.root)
        with patch.object(train, "training_plan", return_value=({}, [], [])), patch("builtins.print") as report:
            target = self.root / "training"
            train.train(SimpleNamespace(dry_run=True, out=target, mode="minilm", length=128, resume=False))
            report.assert_called_once()
            self.assertFalse(target.exists())

    def test_blind_resume_requires_same_text_and_preserves_worksheet(self):
        self.expanded_release()
        import subprocess
        import sys

        def command(*extra):
            return subprocess.run(
                [sys.executable, str(Path(pilot.__file__)), "blind", "--draft", "--sources",
                 str(self.root / "sources.csv"), "--pairs", str(self.root / "pairs.csv"),
                 "--out", str(self.root / "blind.csv"), *extra],
                capture_output=True, text=True,
            )

        self.assertEqual(command().returncode, 0)
        before = data.sha(self.root / "blind.csv")
        self.assertIn('"cache_hit": true', command("--resume").stdout)
        self.assertEqual(data.sha(self.root / "blind.csv"), before)
        path = self.root / "blind.csv"
        original = path.read_text(encoding="utf-8-sig")
        path.write_text(original.replace("Fixture red a 1 1,", "Edited excerpt,", 1), encoding="utf-8")
        rejected = command("--resume")
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("differs", rejected.stderr)

    def test_calibration_ties_and_holdout_small_support(self):
        rows = [
            {"label": label, "category": tag, "tags": [tag], "group": str(i)}
            for i, (label, tag) in enumerate([
                (1, "paraphrase_low_overlap"), (0, "contradiction_negation"),
                (1, "paraphrase_high_overlap"), (0, "same_topic_different_claim"),
            ])
        ]
        labels = np.array([row["label"] for row in rows])
        threshold, selection = evaluate.choose(rows, labels, np.array([.9, .2, .8, .2]))
        self.assertEqual((threshold, selection), (.8, "calibration_targets"))
        holdout = evaluate.model_metrics(rows, np.array([.9, .2, .8, .2]), threshold)
        self.assertEqual((holdout["roc_auc"], holdout["average_precision"]), (1.0, 1.0))
        self.assertEqual(evaluate.intervals(rows, np.array([.9, .2, .8, .2]), threshold)["status"],
                         "insufficient_independent_groups")
        self.assertFalse(evaluate.passing({"mode": "minilm", "release": {"holdout_independent": True},
                                           "selection": selection, "calibration": holdout, "holdout": holdout}))
        tied = evaluate.ranking_metrics(labels, np.ones(4))
        self.assertEqual(tied, {"roc_auc": .5, "average_precision": .5})

    def test_mutated_candidate_manifest_or_weights_fail_before_scoring(self):
        for name in ("model.safetensors", "config.json", "tokenizer.json"):
            (self.root / name).write_text("fixture", encoding="utf-8")
        hashes = train.model_hashes(self.root)
        manifest = train.RECIPE | {"release": {}, "mode": "minilm", "max_length": 128, "file_sha256": hashes}
        data.write_json(self.root / "model-manifest.json", manifest)
        self.assertEqual(evaluate.artifact(self.root, release={})["file_sha256"], hashes)
        (self.root / "tokenizer.json").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differ from the manifest"):
            evaluate.artifact(self.root, release={})
