import os
import subprocess
import sys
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
from .services import academic_search_cache, candidate_snapshot_store, full_pipeline, openalex, semantic_scholar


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

    def test_same_candidate_can_return_different_external_pdf_after_cache_reset(self):
        url = "https://example.org/updated.pdf"
        work = {"best_oa_location": {"is_oa": True, "pdf_url": url}}
        openalex._cached_pdf_text.cache_clear()
        self.addCleanup(openalex._cached_pdf_text.cache_clear)
        with patch.object(openalex, "is_safe_public_url", return_value=True), patch.object(
            openalex, "download_pdf_bytes", side_effect=[b"first PDF", b"updated PDF"],
        ) as download, patch.object(
            openalex, "extract_pdf_fulltext", side_effect=lambda data: {"text": data.decode(), "pages": 1},
        ):
            self.assertEqual(openalex.get_work_fulltext(work)["text"], "first PDF")
            self.assertEqual(openalex.get_work_fulltext(work)["text"], "first PDF")
            openalex._cached_pdf_text.cache_clear()
            self.assertEqual(openalex.get_work_fulltext(work)["text"], "updated PDF")
        self.assertEqual(download.call_count, 2)


class CandidateSnapshotStoreTests(SimpleTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "snapshots.sqlite3"
        self.enterContext(override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=self.path))

    def test_complete_snapshot_survives_new_django_process(self):
        source = {"title": "Sumber publik"}
        candidate_snapshot_store.write_candidate_snapshot("test-key", [source], {"search_partial": False})
        result = subprocess.run(
            [sys.executable, "-c", (
                "import django, sys; django.setup(); "
                "from django.conf import settings; "
                "from detector.services.candidate_snapshot_store import read_candidate_snapshot; "
                "settings.ACADEMIC_CANDIDATE_SNAPSHOT_PATH = sys.argv[1]; "
                "snapshot = read_candidate_snapshot('test-key'); "
                "assert snapshot.is_fresh() and snapshot.sources == [{'title': 'Sumber publik'}]"
            ), str(self.path)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode())

    @override_settings(
        ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS=10,
        ACADEMIC_CANDIDATE_SNAPSHOT_STALE_MAX_AGE_SECONDS=40,
        ACADEMIC_CANDIDATE_SNAPSHOT_MAX_ENTRIES=2,
        ACADEMIC_CANDIDATE_SNAPSHOT_MAX_BYTES=150,
    )
    def test_cleanup_bounds_payload_and_expired_entries(self):
        store = candidate_snapshot_store
        with patch.object(store.time, "time", return_value=100) as clock:
            store.write_candidate_snapshot("first", [{"title": "A" * 60}], {"search_partial": False})
            clock.return_value = 101
            store.write_candidate_snapshot("second", [{"title": "B" * 60}], {"search_partial": False})
            self.assertIsNone(store.read_candidate_snapshot("first"))
            store.write_candidate_snapshot("second", [{"title": "Partial"}], {"search_partial": True})
            store.write_candidate_snapshot("second", [{"title": "Too large" * 30}], {"search_partial": False})
            self.assertEqual(store.read_candidate_snapshot("second").sources, [{"title": "B" * 60}])
            clock.return_value = 102
            store.write_candidate_snapshot("third", [{"title": "C"}], {"search_partial": False})
            store.write_candidate_snapshot("fourth", [{"title": "D"}], {"search_partial": False})
            self.assertIsNone(store.read_candidate_snapshot("second"))
            clock.return_value = 114
            snapshot = store.read_candidate_snapshot("third")
            self.assertFalse(snapshot.is_fresh())
            self.assertTrue(snapshot.can_fallback())
            clock.return_value = 142
            store.cleanup_candidate_snapshots()
            self.assertIsNone(store.read_candidate_snapshot("third"))
            self.assertIsNone(store.read_candidate_snapshot("fourth"))


class SemanticScholarClientTests(SimpleTestCase):
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "snapshots.sqlite3"
        self.enterContext(override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=path))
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

        with patch.object(semantic_scholar.time, "time", side_effect=lambda: clock[0]), patch.object(
            semantic_scholar.time, "monotonic", side_effect=lambda: clock[0],
        ), patch.object(semantic_scholar.time, "sleep", side_effect=sleep), patch.object(
            semantic_scholar.requests, "get", side_effect=get,
        ), patch.object(academic_search_cache, "uniform", return_value=0.2), patch.object(
            semantic_scholar, "uniform", return_value=0.1,
        ), self.assertLogs(
            "detector.academic_search", level="INFO",
        ) as logs:
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "Batas laju"):
                self.search("cuplikan rahasia")
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "Batas laju"):
                self.search("Pencarian berbeda")
            self.assertEqual(len(request_times), 2)
            clock[0] = 43
            self.assertEqual(self.search("cuplikan rahasia"), [])
            self.assertEqual(self.search("cuplikan rahasia"), [])

        for observed, expected in zip(request_times, [10.0, 12.0, 43], strict=True):
            self.assertAlmostEqual(observed, expected)
        output = "\n".join(logs.output)
        for diagnostic in ("exception=Timeout", "retry=True", "http_status=429",
                           "retry=False cooldown_s=30.10", "http_status=200", "duration_ms=", "cache=hit", "cache=miss"):
            self.assertIn(diagnostic, output)
        self.assertNotIn("mock-key", output)
        self.assertNotIn("cuplikan rahasia", output)

    def test_long_cooldown_skips_uncached_requests_then_allows_recovery(self):
        responses = [
            reply(payload={"data": [paper()]}),
            reply(429, headers={"Retry-After": "60"}),
            reply(payload={"data": [paper()]}),
        ]
        with patch.object(semantic_scholar.time, "time", return_value=10) as wall, patch.object(
            semantic_scholar.time, "monotonic", return_value=10,
        ) as clock, patch.object(
            semantic_scholar.requests, "get", side_effect=responses,
        ) as get:
            cached_results = self.search("Pencarian tersimpan")
            clock.return_value = wall.return_value = 12
            with self.assertRaises(semantic_scholar.SemanticScholarError):
                self.search()
            with self.assertRaisesMessage(semantic_scholar.SemanticScholarError, "Batas laju"):
                self.search("Permintaan akademik berbeda")
            self.assertEqual(self.search("Pencarian tersimpan"), cached_results)
            self.assertEqual(get.call_count, 2)
            clock.return_value = wall.return_value = 73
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
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "snapshots.sqlite3"
        self.enterContext(override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=path))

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

    def test_partial_without_snapshot_fails(self):
        with patch.object(full_pipeline, "search_literature", return_value=[]), patch.object(
            full_pipeline, "search_semantic_scholar", side_effect=semantic_scholar.SemanticScholarError,
        ), self.assertRaises(academic_search_cache.AcademicSearchError):
            full_pipeline.collect_sources("Dokumen lampiran", ["Cuplikan lain"], "")

    def test_cooldown_recovery_keeps_successful_queries_and_obeys_scan_budget(self):
        queries = ["Kueri pertama", "Kueri kedua", "Kueri ketiga"]
        for budget, retry_status, expected_queries in (
            (60, 200, [0, 1, 1, 2]),
            (60, 429, [0, 1, 1]),
            (20, 200, [0, 1]),
        ):
            with self.subTest(budget=budget, retry_status=retry_status), TemporaryDirectory() as directory:
                clock = [100.0]

                def sleep(delay):
                    clock[0] += delay

                with override_settings(
                    ACADEMIC_SEARCH_BUDGET_SECONDS=budget,
                    ACADEMIC_CANDIDATE_SNAPSHOT_PATH=Path(directory) / "snapshots.sqlite3",
                ), patch.object(full_pipeline, "create_search_queries", return_value=queries), patch.object(
                    full_pipeline, "search_literature", return_value=[],
                ) as openalex_search, patch.object(
                    semantic_scholar.time, "time", side_effect=lambda: clock[0],
                ), patch.object(
                    semantic_scholar.time, "monotonic", side_effect=lambda: clock[0],
                ), patch.object(semantic_scholar.time, "sleep", side_effect=sleep), patch.object(
                    semantic_scholar.requests, "get", side_effect=[
                        reply(payload={"data": [paper()]}), reply(429, headers={"Retry-After": "35"}),
                        reply(retry_status, payload={"total": 0}), reply(payload={"data": []}),
                    ],
                ) as get:
                    if budget == 60 and retry_status == 200:
                        sources, stats = full_pipeline.collect_sources("Judul", [], "", refresh_sources=True)
                        self.assertEqual(len(sources), 1)
                        self.assertFalse(stats["search_partial"])
                    else:
                        with self.assertRaises(academic_search_cache.AcademicSearchError):
                            full_pipeline.collect_sources("Judul", [], "", refresh_sources=True)
                    self.assertEqual(openalex_search.call_count, 3)
                    self.assertEqual(
                        [call.kwargs["params"]["query"] for call in get.call_args_list],
                        [queries[index] for index in expected_queries],
                    )
                    if budget == 60:
                        self.assertGreaterEqual(clock[0], 137)
                    else:
                        self.assertLess(clock[0], 120)

    def test_reports_failure_if_both_providers_fail(self):
        with patch.object(full_pipeline, "search_literature", side_effect=RuntimeError("unavailable")), patch.object(
            full_pipeline, "search_semantic_scholar", side_effect=semantic_scholar.SemanticScholarError("unavailable"),
        ), self.assertRaisesMessage(RuntimeError, "Pencarian sumber akademik gagal"):
            full_pipeline.collect_sources("Dokumen lampiran", [], "")

    def test_successful_empty_result_is_distinct_from_an_outage(self):
        with patch.object(full_pipeline, "search_literature", return_value=[]), patch.object(
            full_pipeline, "search_semantic_scholar", return_value=[],
        ):
            self.assertEqual(full_pipeline.collect_sources("Dokumen lampiran", [], "")[0], [])

    def test_disabled_provider_keeps_openalex_only(self):
        with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_ENABLED": "False"}), patch.object(
            full_pipeline, "search_literature", return_value=[],
        ), patch.object(full_pipeline, "search_semantic_scholar") as search:
            sources, stats = full_pipeline.collect_sources("Dokumen lampiran", [], "")
            self.assertEqual(sources, [])
            self.assertFalse(stats["search_partial"])
        search.assert_not_called()

    def test_enabled_provider_requires_key(self):
        with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_API_KEY": ""}), self.assertRaises(
            academic_search_cache.AcademicSearchError,
        ):
            full_pipeline.collect_sources("Dokumen lampiran", [], "")

    @override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS=47)
    def test_snapshot_identity_covers_document_scope_pipeline_and_provider_parameters(self):
        cache.clear()
        self.addCleanup(cache.clear)
        args = ("Judul dokumen pribadi", ["cuplikan rahasia dokumen"], "")
        identity = {"document_hash": "hash-dokumen-uji", "snapshot_scope": 1}
        source = {"title": "Sumber publik", "doi": "10.1234/public", "text": DOCUMENT_TEXT}
        with patch.object(full_pipeline, "search_literature", return_value=[source]), patch.object(
            full_pipeline, "search_semantic_scholar", return_value=[],
        ), patch.object(full_pipeline, "write_candidate_snapshot", wraps=candidate_snapshot_store.write_candidate_snapshot) as write:
            self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")
            key, *content = write.call_args.args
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
            with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_API_KEY": "rotated-mock-key"}):
                self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")
            self.assertEqual(
                full_pipeline.collect_sources(args[0], ["query berbeda"], "", **identity)[1]["snapshot_status"], "miss",
            )
            with patch.object(academic_search_cache.time, "time", return_value=academic_search_cache.time.time() + 48):
                self.assertEqual(full_pipeline.collect_sources(*args, **identity)[1]["snapshot_status"], "miss")

    @override_settings(
        ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS=10,
        ACADEMIC_CANDIDATE_SNAPSHOT_STALE_MAX_AGE_SECONDS=40,
    )
    def test_expired_snapshot_falls_back_on_rate_limit_only_for_the_same_identity(self):
        title = "Dokumen lampiran"
        chunks = ["Cuplikan akademik"]
        identity = {"document_hash": "hash-dokumen-uji", "snapshot_scope": 1}
        old = {"title": "Sumber awal", "doi": "10.1234/old", "text": DOCUMENT_TEXT}
        new = {**old, "title": "Sumber baru", "doi": "10.1234/new"}
        with patch.object(candidate_snapshot_store.time, "time", return_value=100) as clock, patch.object(
            full_pipeline, "search_literature", return_value=[old],
        ) as oa:
            with patch.object(full_pipeline, "search_semantic_scholar", return_value=[]):
                complete, _ = full_pipeline.collect_sources(title, chunks, "", **identity)
            clock.return_value = 111
            oa.return_value = [new]
            with patch.object(
                semantic_scholar.time, "monotonic", return_value=10,
            ), patch.object(
                semantic_scholar.requests, "get", return_value=reply(429),
            ) as get:
                sources, stats = full_pipeline.collect_sources(title, chunks, "", **identity)
                self.assertEqual(sources, complete)
                self.assertEqual(stats["snapshot_status"], "stale_on_error")
                self.assertFalse(stats["search_partial"])
                get.assert_called_once()
                with patch.dict(os.environ, {"SEMANTIC_SCHOLAR_API_KEY": "rotated-mock-key"}), override_settings(
                    ACADEMIC_SEARCH_BUDGET_SECONDS=10,
                ), self.assertRaises(academic_search_cache.AcademicSearchError):
                    full_pipeline.collect_sources(title, chunks, "", **identity)
            clock.return_value = 120
            oa.side_effect = RuntimeError("OpenAlex unavailable")
            with patch.object(semantic_scholar, "_wait_for_request_slot"), patch.object(
                semantic_scholar.time, "sleep",
            ), patch.object(semantic_scholar.requests, "get", side_effect=requests.ReadTimeout):
                sources, stats = full_pipeline.collect_sources(title, chunks, "", **identity, refresh_sources=True)
            self.assertEqual(sources, complete)
            self.assertEqual(stats["snapshot_status"], "stale_on_error")
            clock.return_value = 140
            oa.side_effect = None
            with patch.object(
                full_pipeline, "search_semantic_scholar", side_effect=semantic_scholar.SemanticScholarError,
            ), self.assertRaises(academic_search_cache.AcademicSearchError):
                full_pipeline.collect_sources(title, chunks, "", **identity)


@patch.dict(os.environ, TEST_CONFIGURATION)
class SemanticScholarDetectionTests(TestCase):
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "snapshots.sqlite3"
        self.enterContext(override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=path))

    def test_repeated_scan_keeps_ranking_fulltext_citations_and_report_consistent(self):
        client = APIClient()
        user = User.objects.create_user(username="consistency-tester")
        other_user = User.objects.create_user(username="different-tester")
        client.force_authenticate(user=user)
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
        ) as predict:
            snapshots = []
            query_batches = []
            search_metadata = []
            for scan in range(6):
                queries.clear()
                if scan == 1:
                    cache.clear()
                if scan == 2:
                    works.reverse()
                if scan == 3:
                    semantic_payload = {"unexpected": "invalid provider response"}
                if scan in {4, 5}:
                    client.force_authenticate(user=other_user if scan == 4 else user)
                upload = SimpleUploadedFile("test.docx", buffer.getvalue())
                body = {"title": "Dokumen lampiran", "file": upload}
                if scan in {2, 3, 4}:
                    body["refresh_sources"] = "true"
                response = client.post("/api/detect/", body, format="multipart")
                if scan == 4:
                    self.assertEqual(response.status_code, 503, response.json())
                    self.assertIn("Pencarian sumber akademik gagal", response.json()["message"])
                    self.assertNotIn("similarity_index", response.json())
                    job = AnalysisJob.objects.get(document__uploaded_by=other_user)
                    self.assertEqual(job.status, AnalysisJob.Status.FAILED)
                    self.assertFalse(job.chunks.exists())
                    self.assertFalse(hasattr(job, "report"))
                    continue
                self.assertEqual(response.status_code, 200, response.json())
                result = response.json()
                self.assertNotIn("provider_stats", result)
                self.assertEqual(response["Cache-Control"], "private, no-store")
                for chunk in result["chunks"]:
                    for match in chunk["matches"]:
                        self.assertFalse({"embedding_model", "cross_score", "minilm_score", "provider"} & match.keys())
                pdf = PdfReader(Path(directory) / "reports" / result["report_filename"])
                report_text = "\n".join(page.extract_text() for page in pdf.pages)
                report_id = f"ID laporan: AK-{result['analysis_id']}"
                self.assertIn(report_id, report_text)
                report_text = report_text.replace(report_id, "")
                if scan in {1, 3, 5}:
                    notice = "Pemeriksaan ini menggunakan sumber yang tersimpan dari pencarian sebelumnya."
                    self.assertIn(notice, report_text)
                    report_text = report_text.replace(notice + "\n", "")
                snapshots.append(({
                    key: result[key] for key in (
                        "raw_similarity_index", "similarity_index", "citation_stats", "matched_sources",
                        "matched_chunks", "total_chunks", "chunks", "source_similarities",
                    )
                }, report_text))
                query_batches.append(queries.copy())
                search_metadata.append(result["source_search"])

        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])
        self.assertEqual(snapshots[0], snapshots[3])
        self.assertEqual(snapshots[0], snapshots[4])
        self.assertEqual(search_metadata, [
            {"partial": False, "stored_sources": False},
            {"partial": False, "stored_sources": True},
            {"partial": False, "stored_sources": False},
            {"partial": False, "stored_sources": True},
            {"partial": False, "stored_sources": True},
        ])
        self.assertEqual(predict.call_count, 5)
        self.assertEqual(query_batches[0], query_batches[2])
        self.assertEqual(query_batches[1], [])
        self.assertEqual(query_batches[4], [])
        self.assertEqual(
            [call.args[0] for call in download.call_args_list],
            ["https://example.org/a.pdf"],
        )
        result, report_text = snapshots[0]
        self.assertEqual(result["citation_stats"]["excluded_source_matches"], 1)
        self.assertIn("Penulis: Penulis Semantic Uji", report_text)
        self.assertNotIn("KONTRIBUSI PENYEDIA SUMBER", report_text)
        self.assertNotIn("Semantic Scholar", report_text)

    def test_detect_aborts_before_embedding_when_openalex_fails(self):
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
            self.assertEqual(response.status_code, 503, response.json())
            self.assertEqual(response.json()["message"], "Pencarian sumber akademik gagal. Silakan coba lagi.")
            self.assertNotIn("similarity_index", response.json())
            self.assertFalse(SourceJournal.objects.exists())
            job = AnalysisJob.objects.get()
            self.assertEqual(job.status, AnalysisJob.Status.FAILED)
            self.assertFalse(hasattr(job, "report"))
            self.assertLess(job.progress_percent, 100)
            self.assertFalse(list(Path(directory).rglob("*.pdf")))
            full_pipeline.embedding_model.encode.assert_not_called()
            full_pipeline.cross_encoder.predict.assert_not_called()

    def test_failed_pdf_leaves_no_score_or_report(self):
        user = User.objects.create_user(username="pdf-failure-tester")
        client = APIClient()
        client.force_authenticate(user=user)
        document = Document()
        document.add_paragraph(DOCUMENT_TEXT)
        buffer = BytesIO()
        document.save(buffer)
        upload = SimpleUploadedFile("test.docx", buffer.getvalue())

        def broken_report(*, output_path, **kwargs):
            Path(output_path).write_bytes(b"partial report")
            raise OSError("private path")

        with TemporaryDirectory() as directory, override_settings(
            BASE_DIR=Path(directory), MEDIA_ROOT=Path(directory) / "media",
        ), patch("detector.services.antikopas_service.analyze_antikopas", return_value={
            "similarity_index": 80, "total_chunks": 5, "matched_chunks": 4, "chunks": [],
        }), patch("detector.services.report_generator.generate_report", side_effect=broken_report):
            response = client.post("/api/detect/", {"title": "Dokumen", "file": upload}, format="multipart")
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("similarity_index", response.json())
            self.assertNotIn("private path", response.json()["message"])
            job = AnalysisJob.objects.get()
            self.assertEqual(job.status, AnalysisJob.Status.FAILED)
            self.assertEqual(job.similarity_index, 0)
            self.assertFalse(hasattr(job, "report"))
            self.assertFalse(list(Path(directory).rglob("*.pdf")))
            self.assertEqual(client.get("/api/analyses/stats/").json()["completed_analyses"], 0)
