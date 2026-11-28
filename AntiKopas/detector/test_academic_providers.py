import os
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.core.cache import cache
from django.test import SimpleTestCase, override_settings

from .services import academic_providers as adapters, full_pipeline
from .services.academic_search_cache import AcademicSearchError


ABSTRACT = " ".join(["Artikel ini membahas kebijakan pendidikan Indonesia dan praktik penelitian di sekolah."] * 3)
DOI = "10.1234/education"
PDF = "https://example.org/education.pdf"


def crossref_item():
    return {
        "title": ["Studi pendidikan"], "abstract": f"<jats:p>{ABSTRACT}</jats:p>", "DOI": DOI,
        "type": "journal-article", "issued": {"date-parts": [[2024, 1, 1]]},
        "author": [{"given": "Ayu", "family": "Sari"}],
        "link": [{"URL": PDF, "content-version": "vor", "content-type": "application/pdf"}],
        "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/", "content-version": "vor"}],
    }


def doaj_item():
    return {"id": "article", "bibjson": {
        "title": "Studi pendidikan", "abstract": ABSTRACT, "year": "2024",
        "journal": {"country": "ID"}, "author": [{"name": "Ayu Sari"}],
        "identifier": [{"type": "doi", "id": DOI}],
        "link": [{"type": "fulltext", "url": PDF, "content_type": "PDF"}],
    }}


def reply(status, payload=None, headers=None):
    return Mock(status_code=status, headers=headers or {}, json=Mock(return_value=payload))


class AcademicProviderTests(SimpleTestCase):
    def setUp(self):
        cache.clear()
        self.addCleanup(cache.clear)
        self.providers = {p.name: p for p in adapters.AcademicProviderManager().providers}

    def test_adapter_contracts(self):
        fixtures = {
            "openaire": {
                "id": "article", "mainTitle": "Studi pendidikan", "descriptions": [ABSTRACT],
                "publicationDate": "2024-01-01", "authors": [{"fullName": "Ayu Sari"}],
                "pids": [{"scheme": "doi", "value": DOI}],
                "instances": [{"type": "Article", "accessRight": {"label": "OPEN"}, "urls": [PDF]}],
            },
            "doaj": doaj_item(),
            "crossref": crossref_item(),
            "core": {"id": 1, "title": "Studi pendidikan", "abstract": ABSTRACT, "yearPublished": 2024,
                     "doi": DOI, "authors": [{"name": "Ayu Sari"}], "documentType": "journal-article",
                     "downloadUrl": PDF, "license": "https://creativecommons.org/licenses/by/4.0/"},
        }
        for name, fixture in fixtures.items():
            with self.subTest(name=name):
                payload = {"message": {"items": [fixture]}} if name == "crossref" else {"results": [fixture]}
                record, = self.providers[name].records(payload)
                self.assertEqual(record["type"], "article")
                self.assertEqual(record["authors"], ["Ayu Sari"])
                self.assertEqual(record["year"], 2024)
                self.assertEqual(record["doi"], f"https://doi.org/{DOI}")
                self.assertEqual(record["text"], ABSTRACT)
                self.assertEqual(record["locations"], [{"is_oa": True, "pdf_url": PDF}])

    def test_does_not_infer_article_or_open_pdf_from_ambiguous_metadata(self):
        item = crossref_item()
        item.update(type="proceedings-article", license=[])
        record = adapters.normalize_crossref(item)
        self.assertEqual(record["type"], "other")
        self.assertFalse(record["locations"])
        self.assertEqual(adapters.normalize_core({"title": "Judul tanpa jenis"})["type"], "other")
        self.assertEqual(adapters.normalize_openaire({"mainTitle": "Tanpa jenis"})["type"], "other")

    @patch.dict(os.environ, {"CROSSREF_MAILTO": "demo@example.org", "CORE_API_KEY": "demo-key"}, clear=True)
    def test_activation_and_optional_credentials(self):
        manager = adapters.AcademicProviderManager()
        self.assertEqual(manager.active, ())
        providers = {p.name: p for p in manager.providers}
        self.assertEqual(providers["crossref"].request("query", 1)[1]["mailto"], "demo@example.org")
        self.assertEqual(providers["core"].request("query", 1)[2]["Authorization"], "Bearer demo-key")
        self.assertNotIn("Authorization", replace(providers["core"], credential="").request("query", 1)[2])
        self.assertIn("%22", providers["doaj"].request('pendidikan "OR"', 1)[0])
        with patch.dict(os.environ, {"DOAJ_ENABLED": "true"}):
            self.assertEqual([p.name for p in adapters.AcademicProviderManager().active], ["doaj"])

    def test_empty_valid_and_error_response_not_cached(self):
        provider = self.providers["doaj"]
        with patch.object(adapters, "update_slot", return_value=0), patch.object(
            adapters.requests, "get", side_effect=[reply(200, {"error": "unavailable"}), reply(200, {"results": []})],
        ) as get:
            kw = {"limit": 5, "refresh": False, "deadline": time.monotonic() + 10}
            with self.assertRaises(AcademicSearchError):
                provider.search("pendidikan", **kw)
            self.assertEqual(provider.search("pendidikan", **kw), [])
            self.assertEqual(provider.search("pendidikan", **kw), [])
            self.assertEqual(get.call_count, 2)

    def test_rate_limit_is_shared_without_inline_retry(self):
        with patch.object(adapters, "update_slot", return_value=0) as slot, patch.object(
            adapters.requests, "get", return_value=reply(429, headers={"Retry-After": "45"}),
        ) as get:
            with self.assertRaises(AcademicSearchError):
                self.providers["core"].search("pendidikan", limit=5, refresh=True, deadline=time.monotonic() + 10)
            get.assert_called_once()
            self.assertEqual(slot.call_args.args, slot.call_args_list[0].args)
            self.assertGreaterEqual(slot.call_args.kwargs["cooldown"], 45)

    @patch.dict(os.environ, {"DOAJ_ENABLED": "true"}, clear=True)
    def test_strict_search_snapshot_and_provider_isolation(self):
        baseline = {"source_id": "W1", "title": "OpenAlex", "doi": DOI, "text": ABSTRACT, "type": "article"}
        with TemporaryDirectory() as directory, override_settings(
            ACADEMIC_CANDIDATE_SNAPSHOT_PATH=Path(directory) / "snapshots.sqlite3",
        ), patch.object(full_pipeline, "search_literature", return_value=[baseline]), patch.object(
            adapters.Provider, "search", return_value=[adapters.normalize_doaj(doaj_item())],
        ) as search:
            args = {"document_hash": "doc-hash", "snapshot_scope": 1, "refresh_sources": True}
            sources, stats = full_pipeline.collect_sources("Dokumen pendidikan", [], "", **args)
            self.assertEqual([source["provider"] for source in sources], ["openalex"])
            self.assertEqual(stats["duplicate"], 1)
            search.side_effect = AcademicSearchError("unavailable")
            saved, stats = full_pipeline.collect_sources("Dokumen pendidikan", [], "", **args)
            self.assertEqual(saved, sources)
            self.assertEqual(stats["snapshot_status"], "stale_on_error")
            with patch.dict(os.environ, {"CROSSREF_ENABLED": "true"}), self.assertRaises(AcademicSearchError):
                full_pipeline.collect_sources("Dokumen pendidikan", [], "", **args)

    def test_openaire_v4_request_uses_hyphenated_path_and_snake_case_pagination(self):
        with patch.object(adapters, "update_slot", return_value=0), patch.object(
            adapters.requests, "get", return_value=reply(200, {"results": []}),
        ) as get:
            result = self.providers["openaire"].search(
                "pendidikan Indonesia", limit=10, refresh=True, deadline=time.monotonic() + 10,
            )
        self.assertEqual(result, [])
        get.assert_called_once()
        self.assertEqual(get.call_args.args, ("https://api.openaire.eu/graph/v4/research-products",))
        self.assertEqual(get.call_args.kwargs["params"], {"search": "pendidikan Indonesia", "page_size": 10})
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_core_uses_trailing_slash_and_never_replays_bearer_to_redirect(self):
        provider = replace(self.providers["core"], credential="synthetic-bearer")
        with patch.object(adapters, "update_slot", return_value=0), patch.object(
            adapters.requests, "get", return_value=reply(301, headers={
                "Location": "https://example.org/redirect",
            }),
        ) as get, self.assertRaises(AcademicSearchError):
            provider.search("pendidikan Indonesia", limit=10, refresh=True, deadline=time.monotonic() + 10)
        get.assert_called_once()
        self.assertEqual(get.call_args.args, ("https://api.core.ac.uk/v3/search/works/",))
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer synthetic-bearer")
        self.assertEqual(get.call_args.kwargs["params"], {"q": "pendidikan Indonesia", "limit": 10})
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

    def test_benchmark_only_prints_safe_allow_and_location(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from tools.benchmark_academic_providers import measure

        cases = (
            ("openaire", 405, {"Allow": "GET, OPTIONS, synthetic-secret"}, "Allow: GET, OPTIONS"),
            ("core", 301, {"Location": "/v3/search/works/?key=synthetic-secret#private"},
             "Location: https://api.core.ac.uk/v3/search/works/"),
            ("core", 301, {"Location": "https://api.core.ac.uk@elsewhere.example/synthetic-secret"},
             "Location: [suppressed]"),
        )
        for name, status, headers, expected in cases:
            with self.subTest(name=name, headers=headers), patch.object(
                adapters.requests, "get", return_value=reply(status, headers=headers),
            ) as get, redirect_stdout(StringIO()) as output:
                provider = self.providers[name]
                self.assertIsNone(measure(name, *provider.request("pendidikan", 10), provider.records))
                get.assert_called_once()
                self.assertFalse(get.call_args.kwargs["allow_redirects"])
                self.assertIn(expected, output.getvalue())
                self.assertNotIn("synthetic-secret", output.getvalue())
                self.assertNotIn("elsewhere.example", output.getvalue())

    def test_doaj_keyword_query_is_literal_and_avoids_exact_phrase(self):
        from urllib.parse import unquote

        url, params, _ = self.providers["doaj"].request(
            'Pendidikan dan sekolah") OR *:* / penelitian%2F Jawa', 25,
        )
        expression = unquote(url.rsplit("/", 1)[1])
        terms = '"pendidikan" OR "sekolah" OR "penelitian" OR "jawa"'
        self.assertEqual(expression, f"title:({terms}) OR bibjson.abstract:({terms})")
        self.assertEqual(params, {"pageSize": 25})

    def test_doaj_old_empty_cache_does_not_mask_new_results(self):
        from .services.academic_search_cache import search_cache_key

        provider = self.providers["doaj"]
        query = "pendidikan sekolah"
        legacy_identity = (*provider.identity[:-1], 1)
        cache.set(search_cache_key("search-v4", "doaj", query, (legacy_identity, 25)), [], 60)
        with patch.object(adapters, "update_slot", return_value=0), patch.object(
            adapters.requests, "get", return_value=reply(200, {"results": [doaj_item()]}),
        ) as get:
            records = provider.search(query, limit=25, refresh=False, deadline=time.monotonic() + 10)
            self.assertEqual(len(records), 1)
            get.assert_called_once()

    @patch.dict(os.environ, {"DOAJ_ENABLED": "true"}, clear=True)
    def test_doaj_old_snapshot_is_not_used_and_result_log_contains_only_counts(self):
        identity = adapters.Provider.identity.fget

        def legacy_identity(provider):
            return (*identity(provider)[:-1], 1)

        query = "Contoh pendidikan privat"
        with TemporaryDirectory() as directory, override_settings(
            ACADEMIC_CANDIDATE_SNAPSHOT_PATH=Path(directory) / "snapshots.sqlite3",
        ), patch.object(full_pipeline, "search_literature", return_value=[]), patch.object(
            adapters.Provider, "search", return_value=[adapters.normalize_doaj(doaj_item())],
        ) as search:
            args = {"document_hash": "test-hash", "snapshot_scope": 14}
            with patch.object(adapters.Provider, "identity", property(legacy_identity)), self.assertLogs(
                "detector.academic_search", level="INFO",
            ) as logs:
                full_pipeline.collect_sources(query, [], "", **args)
            output = "\n".join(logs.output)
            self.assertIn("provider=doaj query_index=1 candidates=1", output)
            self.assertNotIn(query, output)
            search.side_effect = AcademicSearchError("provider unavailable")
            with self.assertRaises(AcademicSearchError):
                full_pipeline.collect_sources(query, [], "", **args)
