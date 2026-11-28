import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pilot


HERE = Path(__file__).resolve().parent


class PilotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.sources = self.directory / "sources.csv"
        self.pairs = self.directory / "pairs.csv"
        sources = [
            dict(source_id=f"S{i}", work_id=f"W{i}", title="Fixture", authors="Penulis uji",
                 year="2024", language="id", publisher="Penerbit uji", doi=f"10.1234/{i}",
                 article_url=f"https://example.org/articles/{i}", version="version-of-record",
                 content_sha256=f"{i:064x}", license="CC-BY-4.0", license_url=pilot.LICENSES["CC-BY-4.0"],
                 evidence_url=f"https://example.org/articles/{i}#license", evidence_excerpt="Fixture CC BY 4.0",
                 verified_by="tester", verified_at="2026-11-28") for i in range(1, 5)
        ]
        pilot.write_csv(self.sources, pilot.SCHEMA["sources"], sources)

    def make_pairs(self, rows=None):
        rows = rows if rows is not None else [
            dict(pair_id="P1", sampling_category="near_copy", source_a="S1", source_b="S2",
                 claim_family_a="family-a", claim_family_b="family-a", locator_a="p1", locator_b="p2",
                 text_a="Cuplikan pertama berisi klaim tertentu.", text_b="Cuplikan kedua menjelaskan klaim tadi."),
            dict(pair_id="P2", sampling_category="contradiction_negation", source_a="S3", source_b="S4",
                 claim_family_a="family-a", claim_family_b="family-b", locator_a="p3", locator_b="p4",
                 text_a="Cuplikan ketiga berisi penjelasan.", text_b="Cuplikan keempat berisi klaim lain."),
        ]
        pilot.write_csv(self.pairs, pilot.SCHEMA["pairs"], rows)
        return rows

    def run_cli(self, command, *extra, expected=0, draft=True):
        result = subprocess.run(
            [sys.executable, str(HERE / "pilot.py"), command, "--sources", str(self.sources),
             "--pairs", str(self.pairs), *(["--draft"] if draft else []), *map(str, extra)],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return json.loads(result.stdout) if expected == 0 else result.stderr

    def test_template_has_all_sampling_slots_but_no_completed_pairs(self):
        self.sources = HERE / "templates/sources.csv"
        self.pairs = HERE / "templates/pairs.csv"
        report = self.run_cli("validate")
        self.assertEqual(report["planned"], pilot.QUOTAS)
        self.assertEqual(sum(report["planned"].values()), 180)
        self.assertEqual(report["completed"], {})
        self.assertIn("missing source_a", self.run_cli("validate", draft=False, expected=2))

    def test_strict_validation_accepts_all_180_completed_sampling_slots(self):
        template = pilot.read_csv(HERE / "templates/pairs.csv", pilot.SCHEMA["pairs"])
        self.make_pairs([dict(row, source_a="S1", source_b="S2", claim_family_a="family-a",
                              claim_family_b="family-a", locator_a="p1", locator_b="p2",
                              text_a=f"Cuplikan A {index}", text_b=f"Cuplikan B {index}")
                         for index, row in enumerate(template)])
        self.assertEqual(self.run_cli("validate", draft=False)["completed"], pilot.QUOTAS)

    def test_block_missing_verified_source(self):
        self.sources = HERE / "templates/sources.csv"
        self.make_pairs()
        self.assertIn("missing verified source", self.run_cli("validate", expected=2))

    def test_reversed_pair_and_legacy_excerpt_detection(self):
        rows = self.make_pairs()
        self.pairs.unlink()
        rows[1]["text_a"], rows[1]["text_b"] = rows[0]["text_b"], rows[0]["text_a"]
        self.make_pairs(rows)
        self.assertIn("duplicate or reversed", self.run_cli("validate", expected=2))
        self.pairs.unlink()
        self.make_pairs(rows[:1])
        old = self.directory / "old.csv"
        pilot.write_csv(old, ["text_a", "text_b"], [{k: rows[1][k] for k in ("text_a", "text_b")}])
        overlap = self.run_cli("validate", "--against", old)["previous_dataset_overlap"][0]
        self.assertEqual(overlap["exact_or_reversed_pair_ids"], ["P1"])
        self.assertEqual(overlap["shared_excerpt_pair_ids"], ["P1"])

    def test_connected_claim_family_cannot_cross_split(self):
        self.make_pairs()
        groups = self.directory / "groups.csv"
        self.run_cli("groups", "--out", groups)
        rows = pilot.read_csv(groups, pilot.GROUPS)
        self.assertEqual({row["group_id"] for row in rows}, {"P1"})
        wrong = self.directory / "wrong.csv"
        pilot.write_csv(wrong, pilot.GROUPS, [dict(row, split=split) for row, split in zip(rows, ("train", "holdout"))])
        self.assertIn("Leakage", self.run_cli("validate", "--splits", wrong, expected=2))

    def test_near_duplicate_excerpt_joins_distinct_sources_and_claim_families(self):
        rows = self.make_pairs()
        self.pairs.unlink()
        passage = "peneliti menelaah data populasi sekolah untuk mengetahui hasil program pada tahap awal"
        rows[0]["text_a"] = passage
        rows[1]["text_a"] = passage + " penelitian"
        rows[1]["claim_family_a"] = "family-c"
        self.make_pairs(rows)
        report = self.run_cli("validate")
        self.assertEqual(report["groups"], 1)
        self.assertEqual(report["near_duplicate_pair_ids"], [["P1", "P2"]])

    def test_blind_agreement_and_adjudication_preserve_human_labels(self):
        self.make_pairs()
        blind = self.directory / "blind.csv"
        self.run_cli("blind", "--out", blind)
        with blind.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            self.assertNotIn("sampling_category", reader.fieldnames)
            rows = list(reader)
        common = dict(citation_a="absent", citation_b="absent", evidence_eligibility="eligible")
        a, b = self.directory / "a.csv", self.directory / "b.csv"
        for file, labels in ((a, ("match", "nonmatch")), (b, ("match", "match"))):
            pilot.write_csv(file, pilot.ANNOTATION, [
                dict(row, substantive_similarity=label, **common) for row, label in zip(rows, labels)
            ])
        queue = self.directory / "queue.csv"
        report = self.run_cli("agreement", "--a", a, "--b", b, "--queue", queue)
        self.assertEqual(report["agreement_by_axis"]["substantive_similarity"]["kappa"], 0)
        self.assertIsNone(report["agreement_by_axis"]["citation_a"]["kappa"])
        self.assertEqual(report["adjudication_needed"], 1)
        self.assertEqual([row["pair_id"] for row in pilot.read_csv(queue, pilot.DECISION)], ["P2"])
        adjudicated, final = self.directory / "adjudicated.csv", self.directory / "final.csv"
        pilot.write_csv(adjudicated, pilot.DECISION, [
            dict(pair_id="P2", substantive_similarity="uncertain", adjudicator="R1", notes="Konteks kurang", **common)
        ])
        report = self.run_cli("finalize", "--a", a, "--b", b, "--adjudication", adjudicated, "--out", final)
        self.assertEqual(report["substantive_similarity"], {"match": 1, "uncertain": 1})
        self.assertEqual(report["quarantined"], 1)
