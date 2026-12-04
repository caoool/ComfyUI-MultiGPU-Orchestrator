import hashlib
import multiprocessing
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auto_profiles import AutoProfileStore, ProfileState


GRAPH = hashlib.sha256(b"test graph").hexdigest()
OTHER_GRAPH = hashlib.sha256(b"other graph").hexdigest()
SIGNATURE = "test GPU UUID, engine build and runtime options"


def record_in_worker(directory, peak):
    store = AutoProfileStore(directory, SIGNATURE)
    for _ in range(10):
        if not store.record(GRAPH, 0, peak):
            return False
    return True


class AutoProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "persistent-state"
        self.store = AutoProfileStore(self.directory, SIGNATURE)

    def test_peak_is_rounded_up_and_follows_the_high_water_across_restarts(self):
        self.assertEqual(self.store.lookup(GRAPH), ProfileState(0, None, 0))
        self.assertTrue(self.store.record(GRAPH, 0, 101))
        reopened = AutoProfileStore(self.directory, SIGNATURE)
        self.assertEqual(reopened.lookup(GRAPH), ProfileState(0, 639, 1))
        self.assertTrue(reopened.record(GRAPH, 0, 80))
        self.assertEqual(self.store.lookup(GRAPH), ProfileState(0, 639, 2))
        self.assertNotIn(SIGNATURE.encode(), self.store.database.read_bytes())

    def test_sample_threshold_and_margin_use_current_configuration(self):
        store = AutoProfileStore(self.directory, SIGNATURE, margin_percent=10, margin_mib=2, min_samples=2)
        self.assertTrue(store.record(GRAPH, 0, 20))
        self.assertEqual(store.lookup(GRAPH), ProfileState(0, None, 1))
        self.assertTrue(store.record(GRAPH, 0, 25))
        self.assertEqual(store.lookup(GRAPH), ProfileState(0, 30, 2))
        self.assertEqual(self.store.lookup(GRAPH), ProfileState(0, 544, 2))

    def test_oom_invalidates_existing_profile_and_fences_older_inflight_measurement(self):
        sibling = AutoProfileStore(self.directory, SIGNATURE)
        self.assertTrue(self.store.record(GRAPH, 0, 800))
        prior = sibling.lookup(GRAPH)
        self.assertTrue(self.store.invalidate(GRAPH))
        self.assertFalse(sibling.record(GRAPH, prior.generation, 810))
        self.assertEqual(sibling.lookup(GRAPH), ProfileState(1, None, 0))
        self.assertTrue(sibling.record(GRAPH, 1, 500))
        self.assertEqual(self.store.lookup(GRAPH), ProfileState(1, 1512, 1))

    def test_oom_on_first_attempt_survives_restart_and_is_scoped_to_device_runtime_and_graph(self):
        self.assertTrue(self.store.invalidate(GRAPH))
        reopened = AutoProfileStore(self.directory, SIGNATURE)
        self.assertEqual(reopened.lookup(GRAPH), ProfileState(1, None, 0))
        self.assertFalse(reopened.record(GRAPH, 0, 100))
        self.assertEqual(reopened.lookup(OTHER_GRAPH), ProfileState(0, None, 0))
        changed_gpu_or_runtime = AutoProfileStore(self.directory, SIGNATURE + " changed")
        self.assertEqual(changed_gpu_or_runtime.lookup(GRAPH), ProfileState(0, None, 0))
        self.assertTrue(changed_gpu_or_runtime.record(GRAPH, 0, 100))
        self.assertEqual(reopened.lookup(GRAPH), ProfileState(1, None, 0))

    def test_paired_oom_requires_fresh_calibration_and_progressively_raises_floor(self):
        store = AutoProfileStore(self.directory, SIGNATURE, margin_percent=0, margin_mib=0)
        self.assertTrue(store.record(GRAPH, 0, 101))
        for generation, expected_floor in [(1, 152), (2, 228)]:
            self.assertTrue(store.invalidate(GRAPH, overlap=True))
            self.assertEqual(store.lookup(GRAPH), ProfileState(generation, None, 0))
            self.assertTrue(store.record(GRAPH, generation, 90))
            self.assertEqual(store.lookup(GRAPH), ProfileState(generation, expected_floor, 1))

    def test_concurrent_worker_processes_preserve_count_and_largest_observation(self):
        peaks = [100, 500, 300, 200]
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
            self.assertTrue(all(pool.map(record_in_worker, [self.directory] * len(peaks), peaks)))
        self.assertEqual(self.store.lookup(GRAPH), ProfileState(0, 1137, 40))

    def test_storage_failures_do_not_allow_pairing(self):
        self.directory.write_text("not a directory")
        with self.assertLogs(level="WARNING"):
            self.assertIsNone(self.store.lookup(GRAPH))
        self.assertFalse(self.store.record(GRAPH, 0, 100))
        self.assertFalse(self.store.invalidate(GRAPH))

    def test_invalid_inputs_and_overflow_never_produce_an_admissible_peak(self):
        for key in ("request body", "", None):
            self.assertIsNone(self.store.lookup(key))
            self.assertFalse(self.store.record(key, 0, 100))
            self.assertFalse(self.store.invalidate(key))
        for invalid in (0, -1, 2**63, True, 1.0, None):
            self.assertFalse(self.store.record(GRAPH, 0, invalid))
        self.assertTrue(self.store.record(GRAPH, 0, 2**63 - 1))
        self.assertIsNone(self.store.lookup(GRAPH).peak_mib)
