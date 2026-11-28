import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import collect_sources as collector
import pilot
import prepare_pairs as curate


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(
            cache=self.root / "cache.json", out=self.root / "pending.csv", failures=self.root / "failures.csv",
            topic=["pendidikan", "kesehatan"], provider=list(collector.PROVIDERS),
            limit=10, max_requests=3, dry_run=False, resume=False,
        )

    def test_dry_run_does_not_touch_network_or_disk(self):
        self.args.dry_run = True
        request = Mock()
        report = collector.discover(self.args, open_request=request)
        self.assertEqual(len(report["jobs"]), 6)
        request.assert_not_called()
        self.assertFalse(list(self.root.iterdir()))

    @patch.dict(os.environ, {"OPENALEX_API_KEY": "fixture-key"}, clear=True)
    def test_three_providers_dedupe_and_cache_only_allowed_pending_metadata(self):
        fixture = {
            "api.openalex.org": {"results": [{
                "doi": "https://doi.org/10.1234/a", "display_name": "Judul A", "language": "id",
                "abstract_inverted_index": {"isi_rahasia": [0]},
            }]},
            "doaj.org": {"results": [{"bibjson": {
                "title": "Judul A", "identifier": [{"type": "doi", "id": "10.1234/a"}],
                "abstract": "isi_rahasia",
            }}]},
            "api.crossref.org": {"message": {"items": [{
                "DOI": "10.1234/A", "title": ["Judul A"], "publisher": "Penerbit uji",
                "license": [{"URL": "https://creativecommons.org/licenses/by/4.0", "content-version": "vor"}],
            }]}},
        }

        def mock_open(request, *, timeout):
            return io.BytesIO(json.dumps(fixture[request.host]).encode())

        with patch.object(collector.time, "sleep"):
            report = collector.discover(self.args, open_request=mock_open)
        self.assertEqual(report, {"requests": 3, "cache_hits": 0, "pending_articles": 1, "failures": 3})
        row, = pilot.read_csv(self.args.out, collector.FIELDS)
        self.assertEqual((row["status"], row["license_hint"], row["license_hint_provider"], row["version_hint"]),
                         ("pending", "CC-BY-4.0", "crossref", "vor"))
        self.assertEqual(row["providers"], "crossref|doaj|openalex")
        for file in (self.args.cache, self.args.out, self.args.failures):
            self.assertNotIn("fixture-key", file.read_text(encoding="utf-8-sig"))
            self.assertNotIn("isi_rahasia", file.read_text(encoding="utf-8-sig"))

        self.args.topic = ["pendidikan"]
        self.args.out, self.args.failures = self.root / "resume.csv", self.root / "resume-errors.csv"
        self.args.resume = True
        request = Mock()
        self.assertEqual(collector.discover(self.args, open_request=request)["cache_hits"], 3)
        request.assert_not_called()

    def test_cooldown_survives_resume_and_failure_report_has_no_request_url(self):
        self.args.provider = ["doaj"]
        request = Mock(side_effect=HTTPError("https://example.org/private", 429, "private",
                                            {"Retry-After": "120"}, None))
        self.assertEqual(collector.discover(self.args, open_request=request)["requests"], 1)
        self.assertEqual([r["error"] for r in pilot.read_csv(self.args.failures, ["error"])], ["http_429", "cooldown"])
        self.assertNotIn("private", self.args.failures.read_text(encoding="utf-8-sig"))
        self.args.out, self.args.failures = self.root / "resume.csv", self.root / "resume-errors.csv"
        self.args.resume = True
        request.reset_mock()
        self.assertEqual(collector.discover(self.args, open_request=request)["requests"], 0)
        request.assert_not_called()

    def test_redirect_handler_rejects_redirects(self):
        self.assertIsNone(collector.NoRedirect().redirect_request(
            None, None, 302, "", {}, "https://example.org",
        ))


class CurationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.artifact = self.artifacts / "S1.txt"
        self.text = "Satu klaim relevan. Klaim lain untuk pembanding."
        self.artifact.write_bytes(self.text.encode())
        self.sources = self.root / "sources.csv"
        pilot.write_csv(self.sources, pilot.SCHEMA["sources"], [dict(
            source_id="S1", work_id="W1", title="Fixture", authors="Penulis uji", year="2025", language="id",
            publisher="Penerbit uji", doi="10.1234/fixture", article_url="https://example.org/fixture",
            version="version-of-record", content_sha256=hashlib.sha256(self.artifact.read_bytes()).hexdigest(),
            license="CC-BY-4.0", license_url=pilot.LICENSES["CC-BY-4.0"], evidence_excerpt="Fixture",
            evidence_url="https://example.org/fixture#license", verified_by="tester", verified_at="2026-11-28",
        )])
        self.extracted = self.root / "extracted"

    def test_changed_artifact_is_rejected_before_extracting(self):
        self.artifact.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "file hash differs"):
            curate.extract(SimpleNamespace(sources=self.sources, artifacts=self.artifacts, out=self.extracted))
        self.assertFalse(self.extracted.exists())

    def test_verified_text_assigns_slots_without_human_labels_and_records_transform(self):
        curate.extract(SimpleNamespace(sources=self.sources, artifacts=self.artifacts, out=self.extracted))
        proposals = self.root / "proposals.csv"
        pilot.write_csv(proposals, curate.PROPOSALS, [dict(
            proposal_id="X1", sampling_category="paraphrase_low_overlap", source_a="S1", source_b="S1",
            claim_family_a="CF1", claim_family_b="CF1", locator_a="p1", locator_b="p1",
            text_a="Satu klaim relevan.", text_b="Pernyataan yang bersangkutan.", method_a="verbatim",
            method_b="human_transform", anchor_b="Satu klaim relevan.", method_notes="Alih bentuk manual", curator="C1",
        )])
        args = SimpleNamespace(sources=self.sources, proposals=proposals, extracted=self.extracted,
                               slots=Path(pilot.__file__).parent / "templates/pairs.csv",
                               out=self.root / "pairs.csv", provenance=self.root / "provenance.csv", draft=True)
        self.assertEqual(curate.prepare(args)["proposals"], 1)
        _, pairs, planned, sampled = pilot.load_dataset(SimpleNamespace(
            sources=args.sources, pairs=args.out, draft=True,
        ))
        self.assertEqual(planned, pilot.QUOTAS)
        self.assertEqual(sampled, {"paraphrase_low_overlap": 1})
        row, = pairs.values()
        self.assertNotIn("substantive_similarity", row)
        log, = pilot.read_csv(args.provenance, ["pair_id", "method_b", "anchor_b"])
        self.assertEqual((log["pair_id"], log["method_b"], log["anchor_b"]),
                         (row["pair_id"], "human_transform", "Satu klaim relevan."))
