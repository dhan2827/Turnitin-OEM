import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import requests
import torch
from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from docx import Document
from pypdf import PdfReader
from rest_framework.test import APIClient

from .models import AnalysisJob, SourceJournal
from .services import full_pipeline, semantic_scholar


DOCUMENT_TEXT = (
    "Evaluasi kemiripan dokumen akademik menggunakan representasi semantik "
    "untuk membandingkan bukti teks dari sumber ilmiah. Pemeringkatan kandidat "
    "membantu peneliti menemukan bagian yang relevan dan menilai keterkaitan "
    "antar sumber dengan memeriksa konteks paragraf dan struktur argumen. "
    "Analisis tersebut mendukung interpretasi laporan secara sistematis "
    "dalam proses penelaahan dokumen penelitian."
)
TEST_CONFIGURATION = {
    "SEMANTIC_SCHOLAR_ENABLED": "True",
    "SEMANTIC_SCHOLAR_API_KEY": "mock-key",
}


def reply(status=200, payload=None, headers=None):
    return Mock(status_code=status, headers=headers or {}, json=Mock(return_value=payload))


def paper(title="Validasi Dokumen Akademik", doi="10.1234/validation", paper_id="paper-1"):
    return {
        "paperId": paper_id,
        "title": title,
        "year": 2025,
        "externalIds": {"DOI": doi},
        "abstract": DOCUMENT_TEXT,
    }


class SemanticScholarClientTests(SimpleTestCase):
    def setUp(self):
        cache.clear()
        self.addCleanup(cache.clear)

    def search(self, query="Dokumen akademik"):
        return semantic_scholar.search_semantic_scholar(query, per_page=25, api_key="mock-key")

    def test_normalizes_and_caches_metadata_without_caching_mutations(self):
        open_access = {
            **paper(),
            "isOpenAccess": True,
            "openAccessPdf": {"url": "https://example.org/paper.pdf"},
        }
        response = reply(payload={"data": [None, paper(paper_id=None), open_access]})
        with patch.object(semantic_scholar, "_wait_for_request_slot"), patch.object(
            semantic_scholar.requests, "get", return_value=response,
        ) as get:
            (source,) = self.search()
            self.assertEqual(source["source_id"], "semantic-scholar:paper-1")
            self.assertEqual(source["doi"], "https://doi.org/10.1234/validation")
            self.assertEqual(source["text_scope"], "abstract")
            self.assertEqual(source["best_oa_location"], {
                "is_oa": True, "pdf_url": "https://example.org/paper.pdf",
            })
            source["text"] = "mutated"
            self.assertEqual(self.search("  dokumen  akademik  ")[0]["text"], DOCUMENT_TEXT)

        get.assert_called_once_with(
            semantic_scholar.SEARCH_URL,
            params={"query": "Dokumen akademik", "limit": 25, "fields": semantic_scholar.FIELDS},
            headers={"x-api-key": "mock-key"},
            timeout=semantic_scholar.TIMEOUT,
            allow_redirects=False,
        )

    def test_retries_timeout_and_rate_limit_with_retry_after(self):
        clock = [10.0]
        request_times = []
        responses = iter([
            requests.Timeout("mock-key; cuplikan rahasia"),
            reply(429, headers={"Retry-After": "2"}),
            reply(payload={"data": []}),
        ])

        def get(*args, **kwargs):
            request_times.append(clock[0])
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        def sleep(delay):
            clock[0] += delay

        with patch.object(semantic_scholar, "_next_request", 0), patch.object(
            semantic_scholar.time, "monotonic", side_effect=lambda: clock[0],
        ), patch.object(semantic_scholar.time, "sleep", side_effect=sleep), patch.object(
            semantic_scholar.requests, "get", side_effect=get,
        ), self.assertLogs("detector.academic_search", level="INFO") as logs:
            self.assertEqual(self.search("cuplikan rahasia"), [])
            self.assertEqual(self.search("cuplikan rahasia"), [])

        self.assertEqual(request_times, [10.0, 11.0, 13.0])
        output = "\n".join(logs.output)
        for diagnostic in ("exception=Timeout", "retry=True", "http_status=429",
                           "http_status=200", "duration_ms=", "cache=hit", "cache=miss"):
            self.assertIn(diagnostic, output)
        self.assertNotIn("mock-key", output)
        self.assertNotIn("cuplikan rahasia", output)

    def test_long_cooldown_skips_uncached_requests_then_allows_recovery(self):
        responses = [
            reply(payload={"data": [paper()]}),
            reply(429, headers={"Retry-After": "60"}),
            reply(payload={"data": [paper()]}),
        ]
        with patch.object(semantic_scholar, "_next_request", 0), patch.object(
            semantic_scholar.time, "monotonic", return_value=10,
        ) as clock, patch.object(
            semantic_scholar.requests, "get", side_effect=responses,
        ) as get:
            cached_results = self.search("Pencarian tersimpan")
            clock.return_value = 11
            with self.assertRaises(semantic_scholar.SemanticScholarError):
                self.search()
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "Batas laju"):
                self.search("Permintaan akademik berbeda")
            self.assertEqual(self.search("Pencarian tersimpan"), cached_results)
            self.assertEqual(get.call_count, 2)
            clock.return_value = 71
            self.assertEqual(self.search("Permintaan akademik berbeda"), cached_results)
        self.assertEqual(get.call_count, 3)

    def test_invalid_payload_and_auth_failure_are_not_cached_or_retried(self):
        with patch.object(semantic_scholar, "_wait_for_request_slot"), patch.object(
            semantic_scholar.requests, "get",
            side_effect=[reply(payload={"error": "invalid response"}), reply(401), reply(payload={"data": [paper()]})],
        ) as get:
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "tidak valid"):
                self.search()
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "HTTP 401"):
                self.search()
            self.assertEqual(len(self.search()), 1)
        self.assertEqual(get.call_count, 3)


@patch.dict(os.environ, TEST_CONFIGURATION)
class CombinedSourceTests(SimpleTestCase):
    def test_deduplicates_normalized_doi_and_title_with_openalex_priority_across_queries(self):
        openalex = {
            "source_id": "W123", "title": "Validasi: Dokumen Akademik",
            "doi": "HTTPS://DOI.ORG/10.1234/VALIDATION", "text": DOCUMENT_TEXT,
        }
        unique = semantic_scholar._source_record(paper("Pemeringkatan Artikel", "10.1234/unique", "unique"))
        by_title = semantic_scholar._source_record(paper(doi="10.1234/other", paper_id="same-title"))
        by_doi = semantic_scholar._source_record(paper("Judul alternatif", paper_id="same-doi"))

        with patch.object(full_pipeline, "search_literature", side_effect=[[], [openalex]]), patch.object(
            full_pipeline, "search_semantic_scholar", side_effect=[[unique, by_title, by_doi], []],
        ), self.assertLogs("detector.academic_search", level="INFO") as logs:
            sources, stats = full_pipeline.collect_sources("Dokumen lampiran", ["Cuplikan lain"], "")

        self.assertEqual(sources, [openalex, unique])
        self.assertEqual(stats["duplicate"], 2)
        self.assertEqual(stats["openalex_fetched"], 1)
        self.assertEqual(stats["semantic_scholar_fetched"], 3)
        self.assertEqual(stats["before_deduplication"], 4)
        self.assertEqual(stats["after_deduplication"], 2)
        self.assertIn("openalex_fetched=1 semantic_scholar_fetched=3", "\n".join(logs.output))

    def test_continues_with_openalex_when_semantic_scholar_fails(self):
        source = {"title": "Sumber OpenAlex", "doi": "10.1234/oa", "text": DOCUMENT_TEXT}
        with patch.object(full_pipeline, "search_literature", return_value=[source]), patch.object(
            full_pipeline, "search_semantic_scholar", side_effect=semantic_scholar.SemanticScholarError("unavailable"),
        ) as search:
            self.assertEqual(full_pipeline.collect_sources("Dokumen lampiran", ["Cuplikan lain"], "")[0], [source])
        self.assertEqual(search.call_count, 2)

    def test_later_query_recovers_after_semantic_scholar_retry_exhaustion(self):
        source = {"title": "Sumber OpenAlex", "doi": "10.1234/oa", "text": DOCUMENT_TEXT}
        responses = [
            requests.ReadTimeout(), requests.ReadTimeout(), requests.ReadTimeout(),
            reply(payload={"data": [paper()]}),
        ]
        cache.clear()
        self.addCleanup(cache.clear)
        with patch.object(full_pipeline, "search_literature", return_value=[source]), patch.object(
            semantic_scholar, "_wait_for_request_slot",
        ), patch.object(semantic_scholar.time, "sleep"), patch.object(
            semantic_scholar.requests, "get", side_effect=responses,
        ) as get:
            sources, stats = full_pipeline.collect_sources("Dokumen lampiran", ["Cuplikan lain"], "")
        self.assertEqual(get.call_count, 4)
        self.assertEqual([item["title"] for item in sources], ["Sumber OpenAlex", paper()["title"]])
        self.assertEqual(stats["semantic_scholar_fetched"], 1)

    def test_reports_failure_if_both_providers_fail(self):
        with patch.object(full_pipeline, "search_literature", side_effect=RuntimeError("unavailable")), patch.object(
            full_pipeline, "search_semantic_scholar", side_effect=semantic_scholar.SemanticScholarError("unavailable"),
        ), self.assertRaisesMessage(RuntimeError, "Pencarian sumber akademik gagal"):
            full_pipeline.collect_sources("Dokumen lampiran", [], "")

    def test_successful_empty_result_is_distinct_from_an_outage(self):
        with patch.object(full_pipeline, "search_literature", side_effect=RuntimeError("unavailable")), patch.object(
            full_pipeline, "search_semantic_scholar", return_value=[],
        ):
            self.assertEqual(full_pipeline.collect_sources("Dokumen lampiran", [], "")[0], [])

    def test_disabled_or_missing_key_keeps_openalex_only(self):
        for config in (
            {"SEMANTIC_SCHOLAR_ENABLED": "False"},
            {"SEMANTIC_SCHOLAR_API_KEY": ""},
        ):
            with self.subTest(config=config), patch.dict(os.environ, config), patch.object(
                full_pipeline, "search_literature", return_value=[],
            ), patch.object(full_pipeline, "search_semantic_scholar") as search, self.assertRaisesMessage(
                RuntimeError, "OpenAlex tidak mengembalikan hasil",
            ):
                full_pipeline.collect_sources("Dokumen lampiran", [], "")
            search.assert_not_called()


@patch.dict(os.environ, TEST_CONFIGURATION)
class SemanticScholarDetectionTests(TestCase):
    def test_detects_and_reports_semantic_scholar_match_when_openalex_fails(self):
        user = User.objects.create_user(username="scholar-tester")
        client = APIClient()
        client.force_authenticate(user=user)

        document = Document()
        document.add_paragraph(DOCUMENT_TEXT)
        buffer = BytesIO()
        document.save(buffer)
        upload = SimpleUploadedFile("test.docx", buffer.getvalue())

        def mock_search(url, **kwargs):
            if url == semantic_scholar.SEARCH_URL:
                return reply(payload={"data": [paper()]})
            if url == "https://api.openalex.org/works":
                return reply(403)
            self.fail(f"Unexpected outbound request: {url}")

        cache.clear()
        self.addCleanup(cache.clear)
        with TemporaryDirectory() as directory, override_settings(
            BASE_DIR=Path(directory), MEDIA_ROOT=Path(directory) / "media",
        ), patch.object(semantic_scholar.requests, "get", side_effect=mock_search), patch.object(
            semantic_scholar, "_wait_for_request_slot",
        ), patch.object(
            full_pipeline.embedding_model, "encode", side_effect=lambda texts, **kwargs: torch.ones((len(texts), 2)),
        ), patch.object(
            full_pipeline.cross_encoder, "predict", side_effect=lambda pairs, **kwargs: [3.5] * len(pairs),
        ):
            response = client.post("/api/detect/", {"title": "Dokumen lampiran", "file": upload}, format="multipart")
            self.assertEqual(response.status_code, 200, response.json())
            result = response.json()
            self.assertGreater(result["matched_chunks"], 0)
            self.assertEqual(result["matched_sources"][0]["doi"], "https://doi.org/10.1234/validation")
            self.assertTrue(SourceJournal.objects.filter(openalex_id="semantic-scholar:paper-1").exists())
            self.assertEqual(AnalysisJob.objects.get(pk=result["analysis_id"]).status, AnalysisJob.Status.COMPLETED)
            pdf = PdfReader(Path(directory) / "reports" / result["report_filename"])
            self.assertIn("Validasi Dokumen Akademik", "\n".join(page.extract_text() for page in pdf.pages))
