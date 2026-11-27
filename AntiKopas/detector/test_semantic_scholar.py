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
from .services import academic_search_cache, full_pipeline, openalex, semantic_scholar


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


class FullTextCacheTests(SimpleTestCase):
    def test_transient_pdf_failure_is_not_cached_but_success_is(self):
        url = "https://example.org/recovery.pdf"
        extracted = {"text": DOCUMENT_TEXT, "pages": 1}
        openalex._cached_pdf_text.cache_clear()
        self.addCleanup(openalex._cached_pdf_text.cache_clear)
        with patch.object(
            openalex, "download_pdf_bytes", side_effect=[None, b"mock PDF"],
        ) as download, patch.object(openalex, "extract_pdf_fulltext", return_value=extracted):
            self.assertIsNone(openalex.retrieve_pdf_text(url))
            recovered = openalex.retrieve_pdf_text(url)
            self.assertEqual(recovered, extracted)
            recovered["text"] = "changed"
            self.assertEqual(openalex.retrieve_pdf_text(url), extracted)
        self.assertEqual(download.call_count, 2)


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
            self.assertEqual(self.search("  Dokumen  akademik  ")[0]["text"], DOCUMENT_TEXT)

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
        ), patch.object(academic_search_cache, "uniform", return_value=0.2), self.assertLogs(
            "detector.academic_search", level="INFO",
        ) as logs:
            self.assertEqual(self.search("cuplikan rahasia"), [])
            self.assertEqual(self.search("cuplikan rahasia"), [])

        for observed, expected in zip(request_times, [10.0, 11.2, 13.4], strict=True):
            self.assertAlmostEqual(observed, expected)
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
            clock.return_value = 72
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

    @override_settings(ACADEMIC_SEARCH_EMPTY_TTL_SECONDS=23)
    def test_recorded_empty_response_with_omitted_data_is_negatively_cached(self):
        with patch.object(semantic_scholar, "_wait_for_request_slot"), patch.object(
            semantic_scholar.requests, "get", side_effect=[
                reply(payload={"total": 1, "offset": 0}),
                reply(payload={"total": 0, "offset": 0, "error": "unexpected"}),
                reply(payload={"total": 0, "offset": 0}),
            ],
        ) as get, patch.object(cache, "set", wraps=cache.set) as write:
            for _ in range(2):
                with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "tidak valid"):
                    self.search()
            write.assert_not_called()
            self.assertEqual(self.search(), [])
            self.assertEqual(self.search(), [])
            self.assertEqual(write.call_args.args[1:], ([], 23))
        self.assertEqual(get.call_count, 3)

    @override_settings(ACADEMIC_SEARCH_EMPTY_TTL_SECONDS=23)
    def test_openalex_metadata_uses_same_empty_cache_policy_and_refresh_bypasses_it(self):
        with patch.object(openalex.requests, "get", side_effect=[
            reply(payload={"unexpected": "invalid"}),
            reply(payload={"results": []}),
            reply(payload={"results": []}),
        ]) as get, patch.object(cache, "set", wraps=cache.set) as write:
            with self.assertRaises(RuntimeError):
                openalex.search_literature("Cache OpenAlex", metadata_only=True)
            write.assert_not_called()
            self.assertEqual(openalex.search_literature("Cache OpenAlex", metadata_only=True), [])
            self.assertEqual(openalex.search_literature("Cache OpenAlex", metadata_only=True), [])
            self.assertEqual(write.call_args.args[1:], ([], 23))
            self.assertEqual(openalex.search_literature("Cache OpenAlex", metadata_only=True, refresh=True), [])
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

        self.assertEqual(sources, [
            {**openalex, "provider": "openalex"},
            {**unique, "provider": "semantic_scholar"},
        ])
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
            self.assertEqual(full_pipeline.collect_sources("Dokumen lampiran", ["Cuplikan lain"], "")[0], [
                {**source, "provider": "openalex"},
            ])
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
            ), patch.object(full_pipeline, "search_semantic_scholar") as search:
                sources, stats = full_pipeline.collect_sources("Dokumen lampiran", [], "")
                self.assertEqual(sources, [])
                self.assertFalse(stats["search_partial"])
            search.assert_not_called()

    @override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS=47)
    def test_snapshot_identity_covers_document_scope_pipeline_and_provider_parameters(self):
        cache.clear()
        self.addCleanup(cache.clear)
        args = ("Judul dokumen pribadi", ["cuplikan rahasia dokumen"], "")
        identity = {"document_hash": "hash-dokumen-uji", "snapshot_scope": 1}
        source = {"title": "Sumber publik", "doi": "10.1234/public", "text": DOCUMENT_TEXT}
        with patch.object(full_pipeline, "search_literature", return_value=[source]), patch.object(
            full_pipeline, "search_semantic_scholar", return_value=[],
        ), patch.object(cache, "set", wraps=cache.set) as write:
            self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")
            key, content, ttl = write.call_args.args
            self.assertEqual(ttl, 47)
            for value in (*args[:1], args[1][0], identity["document_hash"], "mock-key"):
                self.assertNotIn(value, key + repr(content))
            self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "hit")
            for field, value in (("document_hash", "different-hash"), ("snapshot_scope", 2)):
                self.assertEqual(full_pipeline.collect_sources(*args, **{**identity, field: value})[1]["snapshot_status"], "miss")
            for setting, value in (("CANDIDATE_PIPELINE_VERSION", "test-v2"), ("SOURCES_PER_PROVIDER", 12)):
                with patch.object(full_pipeline, setting, value):
                    self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")
            with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_ENABLED": "False"}):
                self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")
            self.assertEqual(
                full_pipeline.collect_sources(args[0], ["query berbeda"], "", **identity)[1]["snapshot_status"], "miss",
            )
            with patch.object(academic_search_cache.time, "time", return_value=academic_search_cache.time.time() + 48):
                self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")


@patch.dict(os.environ, TEST_CONFIGURATION)
class SemanticScholarDetectionTests(TestCase):
    def test_repeated_scan_keeps_ranking_fulltext_citations_and_report_consistent(self):
        client = APIClient()
        client.force_authenticate(user=User.objects.create_user(username="consistency-tester"))
        doc = Document()
        doc.add_paragraph(DOCUMENT_TEXT)
        buffer = BytesIO()
        doc.save(buffer)

        abstract_index = {}
        for position, word in enumerate(DOCUMENT_TEXT.split()):
            abstract_index.setdefault(word, []).append(position)
        works = [
            {
                "id": f"https://openalex.org/W{letter}",
                "display_name": f"Jurnal OpenAlex {letter}",
                "authorships": [{"author": {"display_name": "Penulis OpenAlex Uji"}}],
                "doi": f"https://doi.org/10.1234/{letter}",
                "abstract_inverted_index": abstract_index,
                "best_oa_location": {"is_oa": True, "pdf_url": f"https://example.org/{letter}.pdf"},
            }
            for letter in ("a", "c")
        ]
        queries = []
        semantic_payload = {"data": [{**paper(doi="10.1234/b"), "authors": [{"name": "Penulis Semantic Uji"}]}]}

        def mock_search(url, **kwargs):
            if url == openalex.OPENALEX_URL:
                queries.append(("openalex", kwargs["params"]["search"]))
                return reply(payload={"results": works})
            if url == semantic_scholar.SEARCH_URL:
                queries.append(("semantic_scholar", kwargs["params"]["query"]))
                return reply(payload=semantic_payload)
            self.fail("Unexpected outbound request")

        cache.clear()
        openalex._cached_pdf_text.cache_clear()
        self.addCleanup(cache.clear)
        self.addCleanup(openalex._cached_pdf_text.cache_clear)
        with TemporaryDirectory() as directory, override_settings(
            BASE_DIR=Path(directory), MEDIA_ROOT=Path(directory) / "media",
        ), patch.object(semantic_scholar.requests, "get", side_effect=mock_search), patch.object(
            semantic_scholar, "_wait_for_request_slot",
        ), patch.object(
            openalex, "is_safe_public_url", return_value=True,
        ), patch.object(
            openalex, "download_pdf_bytes", side_effect=lambda url: url.encode(),
        ) as download, patch.object(
            openalex, "extract_pdf_fulltext", side_effect=lambda data: {
                "text": DOCUMENT_TEXT + (" (Santoso, 2023)." if data.endswith(b"/a.pdf") else ""),
                "pages": 1,
            },
        ), patch.object(
            full_pipeline, "MAX_CANDIDATES", 2,
        ), patch.object(
            full_pipeline.embedding_model, "encode", side_effect=lambda texts, **kwargs: torch.ones((len(texts), 2)),
        ), patch.object(
            full_pipeline.cross_encoder, "predict", side_effect=lambda pairs, **kwargs: [3.5] * len(pairs),
        ):
            snapshots = []
            query_batches = []
            search_metadata = []
            for scan in range(5):
                queries.clear()
                if scan == 2:
                    works.reverse()
                if scan == 3:
                    semantic_payload = {"unexpected": "invalid provider response"}
                upload = SimpleUploadedFile("test.docx", buffer.getvalue())
                body = {"title": "Dokumen lampiran", "file": upload}
                if scan in {2, 3}:
                    body["refresh_sources"] = "true"
                response = client.post("/api/detect/", body, format="multipart")
                self.assertEqual(response.status_code, 200, response.json())
                result = response.json()
                pdf = PdfReader(Path(directory) / "reports" / result["report_filename"])
                report_text = "\n".join(page.extract_text() for page in pdf.pages)
                report_id = f"ID laporan: AK-{result['analysis_id']}"
                self.assertIn(report_id, report_text)
                report_text = report_text.replace(report_id, "")
                snapshots.append(({
                    key: result[key] for key in (
                        "raw_similarity_index", "similarity_index", "citation_stats", "matched_sources",
                        "matched_chunks", "total_chunks", "chunks", "source_similarities", "provider_stats",
                    )
                }, report_text))
                query_batches.append(queries.copy())
                search_metadata.append(result["source_search"])

        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])
        self.assertEqual(snapshots[0], snapshots[4])
        self.assertEqual([item["snapshot_status"] for item in search_metadata], ["miss", "hit", "refresh", "partial", "hit"])
        self.assertEqual(query_batches[0], query_batches[2])
        self.assertEqual(query_batches[1], [])
        self.assertEqual(query_batches[4], [])
        self.assertEqual(
            [call.args[0] for call in download.call_args_list],
            ["https://example.org/a.pdf", "https://example.org/c.pdf"],
        )
        result, report_text = snapshots[0]
        self.assertEqual(result["citation_stats"]["excluded_source_matches"], 1)
        self.assertEqual(result["provider_stats"]["openalex"]["fulltext_used"], 1)
        self.assertEqual(result["provider_stats"]["openalex"]["matched_before_citations"], 1)
        self.assertEqual(result["provider_stats"]["openalex"]["reported_sources"], 0)
        self.assertEqual(result["provider_stats"]["semantic_scholar"]["reported_sources"], 1)
        self.assertIn("Penulis: Penulis Semantic Uji", report_text)
        self.assertNotIn("KONTRIBUSI PENYEDIA SUMBER", report_text)
        self.assertNotIn("Semantic Scholar", report_text)
        degraded, _ = snapshots[3]
        self.assertGreater(degraded["provider_stats"]["semantic_scholar"]["query_failures"], 0)
        self.assertEqual(degraded["provider_stats"]["semantic_scholar"]["reported_sources"], 0)
        self.assertEqual(degraded["provider_stats"]["openalex"]["fulltext_used"], 2)
        self.assertEqual(degraded["matched_sources"][0]["doi"], "https://doi.org/10.1234/c")
        self.assertIn("Pencarian sumber belum lengkap", snapshots[3][1])
        self.assertIn("Penulis: Penulis OpenAlex Uji", snapshots[3][1])
        self.assertTrue(search_metadata[3]["partial"])
        self.assertEqual(search_metadata[0]["ranked_out"], 1)
        self.assertTrue(search_metadata[3]["fulltext_limit_reached"])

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
