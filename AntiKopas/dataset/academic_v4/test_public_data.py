import csv
import json
import tempfile
import unittest
from pathlib import Path

import experiment_data as gate
import experiment_eval as evaluator
import public_data as public


class PublicDataTests(unittest.TestCase):
    def fixture(self, root):
        for key, relative in public.INPUTS.items():
            file = root / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            if key.startswith("para"):
                is_test = key == "para_test"
                start = 600 if is_test else 0
                records = [
                    (f"Kalimat sumber penelitian nomor {i}", f"Klaim pembanding ilmiah nomor {i}", i % 2)
                    for i in range(start, start + (30 if is_test else 600))
                ]
                if not is_test:
                    records.extend([
                        ("Klaim pembanding ilmiah nomor 600", "Kalimat sumber penelitian nomor 600", 0),
                        ("Kalimat sumber penelitian nomor 601", "Ada cuplikan teks lain tersendiri", 0),
                    ])
                with file.open("w", encoding="utf-8", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(["sentence1", "sentence2", "label"])
                    writer.writerows(records)
            else:
                candidates = [
                    ("Laporan kajian pembelajaran memuat bukti kuat", "Laporan kajian pembelajaran tidak memuat bukti kuat", "c"),
                    ("Hasil uji dalam laporan meningkat tajam", "Hasil uji dalam laporan tidak meningkat tajam", "c"),
                    ("Program lokal memberi kesempatan bagi warga", "Program lokal tidak memberi kesempatan bagi warga", "n"),
                    ("Siswa menulis artikel panjang di kelas", "Siswa menulis artikel di kelas", "e"),
                ]
                if key == "nli_test":
                    candidates = [("Hasil uji dalam laporan meningkat tajam", "Analisis lain membahas hal berbeda", "n")]
                if key == "nli_val":
                    candidates = []
                with file.open("w", encoding="utf-8") as output:
                    for i, (a, b, label) in enumerate(candidates):
                        output.write(json.dumps({"pair_id": f"{key}-{i}", "premise_id": f"{key}-{i}",
                                                 "premise": a, "hypothesis": b, "label": label}) + "\n")

    def test_native_holdout_deduplication_and_selective_auxiliary_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            manifest, splits = public.fingerprint(root, 4000)
            self.assertEqual(len(splits["holdout"]), 30)
            self.assertEqual({row["source_split"] for row in splits["holdout"]}, {"para_test"})
            self.assertEqual(manifest["excluded"]["train_connected_to_original_test"], 2)
            aux = [row for row in splits["train"] if row["source_split"] == "nli_train"]
            self.assertEqual(len(aux), 1)
            self.assertEqual(aux[0]["original_label"], "c")
            self.assertTrue(manifest["training_below_3000"])
            group_sets = [{row["group"] for row in rows} for rows in splits.values()]
            self.assertEqual(sum(map(len, group_sets)), len(set.union(*group_sets)))

    def test_approval_does_not_allow_changed_sources_or_enable_deployment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            manifest, _ = public.fingerprint(root, 4000)
            gate.write_json(root / "public-prepared.json", manifest)
            self.assertRaises(FileNotFoundError, public.validated, root)
            approval = {"reviewer": "fixture", "authorizes_experiment": True, "datasets": {}}
            for name, prefix in (("id_paraphrase", "para_"), ("indonli", "nli_")):
                approval["datasets"][name] = {
                    "source_url": "https://example.org/source", "license_evidence_url": "https://example.org/license",
                    "license": "fixture", "revision": "fixture", "original_data_rights_reviewed": True,
                    "input_sha256": {key: value["sha256"] for key, value in manifest["inputs"].items()
                                     if key.startswith(prefix)},
                }
            gate.write_json(root / "public-approval.json", approval)
            validated, _ = public.validated(root)
            gate.write_json(root / "public-release.json", validated)
            self.assertEqual(gate.training_release(root, public=True)[0], validated)
            self.assertFalse(evaluator.passing({"mode": "minilm", "release": validated}))
            with (root / public.INPUTS["nli_val"]).open("a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                gate.training_release(root, public=True)

    def test_entailment_neutral_and_additive_negation_are_not_training_targets(self):
        a = "Program membaca memberi kesempatan bagi peserta"
        b = "Program membaca tidak memberi kesempatan bagi peserta"
        self.assertTrue(public.qualifies_nli(a, b, "c"))
        for label in ("n", "e"):
            self.assertFalse(public.qualifies_nli(a, b, label))
        self.assertFalse(public.qualifies_nli(a + " saja", b + " saja", "c"))
