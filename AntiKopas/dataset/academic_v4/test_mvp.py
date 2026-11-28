import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mvp_data as data
import mvp_sources as hints
import pilot
import review_sources as review
from test_workflow import source_row


class MVPTests(unittest.TestCase):
    def test_page_license_hint_does_not_approve_article_and_is_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pending = root / "pending.csv"
            pilot.write_csv(pending, review.CANDIDATE_FIELDS, [{
                "article_url": "https://example.org/paper", "title": "Fixture", "topics": "pendidikan",
            }])
            metadata = b'<meta name="citation_author" content="Peneliti"><meta name="citation_date" content="2025"><meta name="citation_pdf_url" content="/paper.pdf"><a rel="license" href="https://creativecommons.org/licenses/by/4.0/">License</a>'
            response = io.BytesIO(metadata)
            response.headers = Mock()
            response.headers.get_content_type.return_value = "text/html"
            opener = Mock(return_value=response)
            args = SimpleNamespace(pending=pending, review=None, out=root / "review.csv",
                                   cache=root / "cache.json", budget=1, dry_run=False)
            self.assertEqual(hints.run(args, opened=opener, resolve=lambda url: "example.org")["requests"], 1)
            result, = pilot.read_csv(args.out, [*review.REVIEW_FIELDS, *hints.EXTRA])
            self.assertEqual(result["status"], "needs_manual_review")
            self.assertEqual(result["authors"], "Peneliti")
            self.assertEqual(result["page_pdf_hint"], "https://example.org/paper.pdf")
            self.assertEqual(result["download_url"], "")
            self.assertEqual(result["rights_confirmed"], "")
            args.out = root / "resumed.csv"
            self.assertEqual(hints.run(args, opened=opener)["cache_hits"], 1)
            opener.assert_called_once()

    def test_pre_split_rejects_work_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.csv"
            one, two = source_row(1), source_row(2)
            two["work_id"] = one["work_id"]
            pilot.write_csv(path, data.PLAN, [
                {"source_id": "S1", "topic": "pendidikan", "claim_family": "cf1", "split": "train"},
                {"source_id": "S2", "topic": "sosial", "claim_family": "cf2", "split": "holdout"},
            ])
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                data.checked_plan(path, {"S1": one, "S2": two})

    def test_mvp_release_is_explicit_and_never_a_deployment_pass(self):
        from unittest.mock import patch
        import experiment_data, experiment_eval

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"phase": "mvp", "holdout_independent": False}
            data.write_json(root / "mvp-release.json", manifest)
            with patch.object(data, "assemble", return_value=(manifest, {})):
                self.assertEqual(experiment_data.training_release(root, mvp=True), (manifest, {}))
                with self.assertRaises(FileNotFoundError):
                    experiment_data.training_release(root)
            self.assertFalse(experiment_eval.passing({"mode": "minilm", "release": manifest}))

    def test_mvp_annotations_are_separate_and_anchors_cannot_cross_split(self):
        import random

        a = {"source": "S1", "claim_family": "cf1", "split": "calibration", "topic": "ekonomi",
             "locator": "extracted-segment-1", "text": "Klaim dari sampel satu."}
        b = a | {"source": "S2", "claim_family": "cf2", "text": "Klaim dari sampel kedua."}
        pair = next(data.evaluation_pool([a, b], random.Random(42)))
        self.assertEqual(pair["label"], "")
        self.assertEqual(pair["label_origin"], "human_review_pending")
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / "batch.json"
            data.write_json(batch, [{"anchor_id": "S1.1", "text_b": "Contoh transformasi",
                                     "category": "paraphrase_high_overlap", "tool_revision": "fixture", "notes": "uji"}])
            with self.assertRaisesRegex(ValueError, "train anchor"):
                data.batch_pairs(batch, {"S1.1": a})
