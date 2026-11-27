"""Verifikasi isi dan pagination laporan tanpa menjalankan model AI."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pypdf import PdfReader

from .services.report_generator import format_evidence, generate_report


class ReportLayoutTests(TestCase):
    def test_zero_result_is_one_page_and_does_not_invent_categories(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "zero.pdf"
            generate_report(path, "Dokumen <uji> & hasil", 0, 37, 0, [])
            pdf = PdfReader(path)
            text = "\n".join(page.extract_text() for page in pdf.pages)
            self.assertEqual(len(pdf.pages), 1)
            self.assertIn("0.00%", text)
            self.assertIn("Dokumen <uji> & hasil", text)
            self.assertIn("Halaman 1 dari 1", text)
            for invented in ["STUDENT PAPERS", "INTERNET SOURCES", "Terverifikasi Digital"]:
                self.assertNotIn(invented, text)
            for technical in ["SEGMEN", "INFORMASI PEMERIKSAAN", "BASIS INDEKS", "EMBEDDING", "OPENALEX", "BGE-M3"]:
                self.assertNotIn(technical, text.upper())

    def test_source_colors_numbers_evidence_and_links_stay_connected(self):
        source = {"title": "Sumber <A>", "doi": "https://example.org/source-a", "year": 2026}
        chunks = [{"chunk_index": 2, "chunk_text": "Bukti dokumen yang benar.", "matches": [{
            **source, "matched": True, "source_excerpt": "Bukti sumber yang benar.",
            "embedding_model": "cloudflare-bge-m3", "cross_score": 3.2, "text_scope": "abstract",
        }]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.pdf"
            generate_report(path, "Dokumen", 0.25, 4, 1, [source], [
                {**source, "similarity_percentage": 25},
            ], chunks)
            pdf = PdfReader(path)
            self.assertEqual(len(pdf.pages), 2)
            summary, evidence = [page.extract_text() for page in pdf.pages]
            self.assertIn("25.00%", summary)
            self.assertIn("[1]", evidence)
            self.assertIn("Bukti dokumen yang benar.", evidence)
            self.assertIn("Bukti sumber yang benar.", evidence)
            self.assertIn("CUPLIKAN SUMBER [1]", evidence)
            self.assertNotIn("SEGMEN", evidence)
            for number, page in enumerate(pdf.pages, 1):
                self.assertIn(f"Halaman {number} dari 2", page.extract_text())
            links = [a.get_object().get("/A", {}).get("/URI")
                     for page in pdf.pages for a in page.get("/Annots", [])]
            self.assertIn(source["doi"], links)

    def test_many_sources_and_long_evidence_can_flow_across_pages(self):
        sources = [{"title": f"Sumber {i}", "url": f"https://example.org/{i}"} for i in range(20)]
        chunks = [{"chunk_index": 1, "chunk_text": "Bukti panjang. " * 400, "matches": [{
            **sources[0], "matched": True, "source_excerpt": "Sumber panjang. " * 400,
        }]}, {"chunk_index": 2, "chunk_text": "Dokumen untuk sumber terakhir. " * 55, "matches": [{
            **sources[-1], "matched": True, "source_excerpt": "Pembanding sumber terakhir. " * 55,
        }]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "long.pdf"
            generate_report(path, "Judul panjang " * 40, 0.5, 2, 1, sources, chunks=chunks)
            pdf = PdfReader(path)
            self.assertGreater(len(pdf.pages), 2)
            text = "\n".join(page.extract_text() for page in pdf.pages)
            self.assertIn("Sumber 19", text)
            self.assertIn("Bukti panjang.", text)
            self.assertIn("Sumber panjang.", text)
            self.assertIn("cuplikan terpilih", text)
            for number, page in enumerate(pdf.pages, 1):
                self.assertIn(f"Halaman {number} dari {len(pdf.pages)}", page.extract_text())
            summary_page = next(page for page in pdf.pages if "https://example.org/19" in page.extract_text())
            evidence_page = next(page for page in pdf.pages if "[20] Sumber 19" in page.extract_text())
            self.assertNotEqual(summary_page.indirect_reference, pdf.pages[0].indirect_reference)
            self.assertIn("Kembali ke ringkasan sumber", evidence_page.extract_text())
            forward = [a.get_object()["/Dest"] for a in summary_page["/Annots"] if "/Dest" in a.get_object()]
            backward = [a.get_object()["/Dest"] for a in evidence_page["/Annots"] if "/Dest" in a.get_object()]
            self.assertEqual([link[0] for link in forward], [evidence_page.indirect_reference] * 2)
            self.assertEqual([link[0] for link in backward], [summary_page.indirect_reference])
            self.assertEqual(forward[0], forward[1])
            self.assertEqual(forward[0][1], "/XYZ")

    def test_user_report_sorts_sources_and_keeps_evidence_pairings(self):
        lower = {"title": "Sumber cakupan kecil", "doi": "10.1234/kecil"}
        higher = {"title": "Sumber cakupan besar", "doi": "10.1234/besar", "authors": ["Sari & Putra", None]}
        chunks = [
            {
                "chunk_text": f"Isi dokumen {number}. " + "Kalimat dokumen panjang. " * 45,
                "matches": [{
                    **source, "matched": True, "evidence_validation": "semantic_candidate",
                    "review_suggested": number == 1,
                    "source_excerpt": f"Isi pembanding {number}. " + "Kalimat sumber panjang. " * 45,
                    "embedding_model": "Academic V2 BGE-M3",
                }],
            }
            for number, source in enumerate((lower, higher, higher, higher), start=1)
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.pdf"
            generate_report(
                path, "Dokumen", 0.72, 10, 7, [lower, higher],
                [{**lower, "similarity_percentage": 12}, {**higher, "similarity_percentage": 60}],
                chunks, report_id="AK-UJI", checked_at=datetime(2026, 3, 4),
                provider_stats={"openalex": {"fetched": 90}},
                source_search={"partial": True, "snapshot_status": "hit"},
            )
            pdf = PdfReader(path)
            pages = [page.extract_text() for page in pdf.pages]
            text = "\n".join(pages)
            self.assertLess(pages[0].index(higher["title"]), pages[0].index(lower["title"]))
            self.assertIn("[1] Sumber cakupan besar", text)
            self.assertIn("[2] Sumber cakupan kecil", text)
            self.assertIn("Penulis: Sari & Putra", text)
            self.assertEqual(text.count("Penulis:"), 1)
            self.assertIn("ID laporan: AK-UJI", pages[0])
            self.assertIn("04-03-2026", pages[0])
            self.assertIn("tumpang tindih", pages[0])
            self.assertIn("Pencarian sumber belum lengkap", pages[0])
            self.assertIn("Perlu tinjauan", text)
            self.assertIn("Kemiripan semantik", text)
            self.assertNotIn("Isi pembanding 4", text)
            for forbidden in ("KONTRIBUSI", "OPENALEX", "BGE-M3", "ACADEMIC V2", "SNAPSHOT", "HTTP STATUS"):
                self.assertNotIn(forbidden, text.upper())
            for number in (1, 2, 3):
                evidence_page = next(page for page in pages if f"Isi dokumen {number}." in page)
                self.assertIn(f"Isi pembanding {number}.", evidence_page)
                source_number = 2 if number == 1 else 1
                self.assertIn(f"CUPLIKAN SUMBER [{source_number}]", evidence_page)
            self.assertEqual(
                [link.get_object()["/A"]["/URI"] for link in pdf.pages[0]["/Annots"] if "/A" in link.get_object()],
                ["https://doi.org/10.1234/besar", "https://doi.org/10.1234/kecil"],
            )

    def test_inline_highlight_requires_verified_offsets_on_both_excerpts(self):
        evidence = {
            "document_text": "Dokumen <frasa & cocok> saja.",
            "source_text": "Sumber: frasa & cocok.",
            "semantic_match": False, "review_suggested": False,
            "text_alignment": [
                {"document_start": 9, "document_end": 22, "source_start": 8, "source_end": 21},
                {"document_start": 0, "document_end": 7, "source_start": 0, "source_end": 6},
            ],
        }
        document, source, label, _ = format_evidence(evidence)
        self.assertEqual(label, "Kemiripan tekstual")
        for excerpt in (document, source):
            self.assertEqual(excerpt.count("<span"), 1)
            self.assertIn("<b>frasa &amp; cocok</b>", excerpt)
        self.assertIn("&lt;", document)
        document, source, label, _ = format_evidence({**evidence, "text_alignment": None})
        self.assertEqual(label, "")
        self.assertNotIn("<span", document + source)
