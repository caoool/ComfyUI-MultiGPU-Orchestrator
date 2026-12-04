import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auto_profiles import AutoProfileStore, PROFILE_DATABASE
from orchestrator import MultiGpuOrchestrator
from profile_report import profile_summary


class ProfileReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "profiles ?#"

    async def get_status(self, slots, directory):
        with patch.dict(os.environ, {"COMFYUI_MGPU_WORKERS_PER_GPU": str(slots),
                                     "COMFYUI_MGPU_PROFILE_DIR": str(directory)}):
            orchestrator = MultiGpuOrchestrator(SimpleNamespace())
            self.addCleanup(orchestrator.admission.close)
            return json.loads((await orchestrator.status_response()).text)

    async def test_status_requires_both_explicit_directory_and_multiple_slots(self):
        for slots, directory in ((1, self.directory), (2, "")):
            with self.subTest(slots=slots):
                result = await self.get_status(slots, directory)
                self.assertFalse(result["auto_profiling"]["configured"])
                self.assertEqual(result["auto_profiling"]["store_status"], "disabled")
                self.assertEqual(result["workers_per_gpu"], slots)
        self.assertFalse(self.directory.exists())

    async def test_status_preserves_missing_directory_and_database(self):
        result = (await self.get_status(2, self.directory))["auto_profiling"]
        self.assertEqual(result, {
            "configured": True, "scope": "historical_all_devices_and_runtimes", "store_status": "empty",
            "eligible_profiles": 0, "calibrating_profiles": 0,
        })
        self.assertFalse(self.directory.exists())
        self.directory.mkdir()
        self.assertEqual(await profile_summary(str(self.directory)), result)
        self.assertEqual(list(self.directory.iterdir()), [])

    async def test_status_aggregates_graphs_across_historical_scopes_without_mutation(self):
        first = AutoProfileStore(self.directory, "first runtime")
        second = AutoProfileStore(self.directory, "second runtime")
        self.assertTrue(first.record("a" * 64, 0, 900))
        self.assertTrue(second.record("a" * 64, 0, 500))
        self.assertTrue(second.invalidate("b" * 64))
        self.assertTrue(first.record("c" * 64, 0, 2**63 - 1))
        modified_at = first.database.stat().st_mtime_ns
        result = (await self.get_status(2, self.directory))["auto_profiling"]
        self.assertEqual(result, {
            "configured": True, "scope": "historical_all_devices_and_runtimes", "store_status": "ready",
            "eligible_profiles": 2, "calibrating_profiles": 2,
        })
        self.assertEqual(first.database.stat().st_mtime_ns, modified_at)
        self.assertEqual(list(self.directory.iterdir()), [first.database])

    async def test_unreadable_store_does_not_break_status_or_report_zero_counts(self):
        self.directory.mkdir()
        database = self.directory / PROFILE_DATABASE
        database.write_bytes(b"wrong file format")
        result = (await self.get_status(2, self.directory))["auto_profiling"]
        self.assertEqual(result["store_status"], "unavailable")
        self.assertIsNone(result["eligible_profiles"])
        self.assertIsNone(result["calibrating_profiles"])
        self.assertEqual(database.read_bytes(), b"wrong file format")
