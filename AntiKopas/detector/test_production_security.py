import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from .services import semantic_scholar
from .services.shared_rate_limit import update_slot
from .services.snapshot_path import private_snapshot_path


class ProductionSecurityTests(SimpleTestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "private" / "snapshots.sqlite3"
        self.enterContext(override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=self.path))

    def test_concurrent_workers_share_one_reservation_and_cooldown(self):
        worker = """
from unittest.mock import patch
from detector.services.shared_rate_limit import update_slot
with patch('detector.services.shared_rate_limit.time.time', return_value=100):
    print(update_slot('opaque-identity', 1))
"""
        environment = {**os.environ, "ACADEMIC_CANDIDATE_SNAPSHOT_PATH": str(self.path)}

        def run_worker(_):
            return float(subprocess.check_output(
                [sys.executable, "-c", worker], env=environment,
                cwd=Path(__file__).resolve().parents[1], text=True, timeout=15,
            ).strip())

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sorted(pool.map(run_worker, range(4))), [0, 1, 1, 1])
        with patch("detector.services.shared_rate_limit.time.time", return_value=100):
            update_slot("opaque-identity", 1, cooldown=60)
            update_slot("opaque-identity", 1, cooldown=2)
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(list(pool.map(run_worker, range(4))), [60] * 4)
            self.assertEqual(update_slot("different-identity", 1), 0)

    @override_settings(ACADEMIC_SEARCH_CACHE_TTL_SECONDS=0, ACADEMIC_SEARCH_EMPTY_TTL_SECONDS=0)
    def test_coordinator_failure_prevents_outbound_request(self):
        with patch.object(semantic_scholar, "update_slot", side_effect=sqlite3.OperationalError), patch.object(
            semantic_scholar.requests, "get",
        ) as request:
            with self.assertRaises(semantic_scholar.SemanticScholarError):
                semantic_scholar.search_semantic_scholar("kata pencarian", per_page=25, api_key="fixture-key")
        request.assert_not_called()

    def test_rejects_public_directories_and_primary_database(self):
        public = self.directory / "public"
        database = self.directory / "application.sqlite3"
        with override_settings(
            STATIC_ROOT=public,
            MEDIA_ROOT=self.directory / "media",
            ACADEMIC_PUBLIC_ROOTS=(self.directory / "extra",),
        ):
            for path in (public / "db.sqlite3", self.directory / "media/db.sqlite3",
                         self.directory / "extra/db.sqlite3"):
                with self.subTest(path=path), override_settings(ACADEMIC_CANDIDATE_SNAPSHOT_PATH=path):
                    with self.assertRaises(ValueError):
                        private_snapshot_path()
        from .services.snapshot_path import resolve_snapshot_path
        with self.assertRaises(ValueError):
            resolve_snapshot_path(database, (), {
                "default": {"ENGINE": "django.db.backends.sqlite3", "NAME": database},
            })

    def test_rejects_symlink_into_public_directory(self):
        public = self.directory / "public"
        public.mkdir()
        alias = self.directory / "alias"
        try:
            alias.symlink_to(public, target_is_directory=True)
        except OSError:
            self.skipTest("Creating directory symlinks requires permission on this host")
        with override_settings(STATIC_ROOT=public, ACADEMIC_CANDIDATE_SNAPSHOT_PATH=alias / "db.sqlite3"):
            with self.assertRaises(ValueError):
                private_snapshot_path()
