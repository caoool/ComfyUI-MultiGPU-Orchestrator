import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_admission import NativeQueue

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from admission import GpuAdmission, gate_prompt_queue
from auto_profiles import AutoProfileStore
from profile_execution import item_key, reset_execution_cache_for_calibration


def status(cached=(), error=None):
    messages = [("execution_cached", {"nodes": list(cached)})]
    messages.append(("execution_error", {"exception_type": error}) if error else ("execution_success", {}))
    return SimpleNamespace(status_str="error" if error else "success", completed=not error, messages=messages)


def item(prompt_id):
    graph = {"1": {"class_type": "EmptyImage", "inputs": {}}, "2": {"class_type": "PreviewImage", "inputs": {}}}
    return (0, prompt_id, graph, {}, ["2"], {})


class WorkerQueue(NativeQueue):
    def task_done(self, item_id, history, status):
        super().task_done(item_id)


class ProfileExecutionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "policy.json").write_text("[100,{}]")
        self.store = AutoProfileStore(self.root, "device-1-runtime", margin_mib=0, margin_percent=0)
        self.graph_hash = self.enterContext(patch("profile_execution.auto_profile_key", return_value="a" * 64))
        self.key = item_key(item("sample"))
        self.measure = self.enterContext(patch("profile_execution.PeakMeasurement.start"))
        self.measure.return_value.finish.return_value = 400
        self.queues = []
        self.gates = []
        for slot in range(3):
            gate = GpuAdmission(self.root, 0, slot, read_free=lambda: 1000, store=self.store)
            self.gates.append(gate)
            self.addCleanup(gate.close)
            queue = WorkerQueue()
            gate_prompt_queue(queue, gate)
            self.queues.append(queue)

    def start(self, slot, name):
        self.queues[slot].queue.append(item(name))
        return self.queues[slot].get(timeout=0)

    def finish(self, slot, result):
        queue = self.queues[slot]
        queue.task_done(next(iter(queue.running)), {}, result)

    def test_waiters_read_first_observation_and_same_card_can_overlap(self):
        self.assertIsNotNone(self.start(0, "cold"))
        self.assertEqual(self.gates[0].calibrating_id, "cold")
        self.assertIsNone(self.start(1, "was-waiting"))
        self.assertIsNone(self.start(2, "also-waiting"))
        self.assertEqual(self.store.lookup(self.key).samples, 0)
        self.finish(0, status())
        self.assertEqual(self.store.lookup(self.key).peak_mib, 400)
        self.assertIsNotNone(self.queues[1].get(timeout=0))
        self.assertIsNotNone(self.queues[2].get(timeout=0))
        self.assertIsNone(self.gates[1].calibrating_id)
        self.assertIsNone(self.start(0, "no-room-for-third"))
        self.finish(1, status())
        self.finish(2, status(error="torch.OutOfMemoryError"))
        self.assertIsNone(self.store.lookup(self.key).peak_mib)
        self.assertIsNotNone(self.queues[0].get(timeout=0))
        self.assertEqual(self.gates[0].calibrating_id, "no-room-for-third")
        self.finish(0, status())
        self.assertGreater(self.store.lookup(self.key).peak_mib, 400)

    def test_partial_cache_execution_error_missing_status_and_failed_probes_never_train(self):
        for i, result in enumerate((status(["1"]), status(error="ValueError"), None)):
            self.assertIsNotNone(self.start(0, str(i)))
            self.finish(0, result)
            self.assertEqual(self.store.lookup(self.key).samples, 0)
        self.measure.return_value.finish.return_value = None
        self.assertIsNotNone(self.start(0, "no telemetry"))
        self.finish(0, status())
        self.assertEqual(self.store.lookup(self.key).samples, 0)

    def test_changed_input_during_execution_and_overlapping_success_never_train(self):
        self.assertIsNotNone(self.start(0, "input replaced"))
        self.graph_hash.return_value = "b" * 64
        self.finish(0, status())
        self.assertEqual(self.store.lookup(self.key).samples, 0)
        self.graph_hash.return_value = "a" * 64
        self.store.record(self.key, 0, 400)
        self.start(0, "first")
        self.start(1, "second")
        self.finish(1, status())
        self.finish(0, status())
        self.assertEqual(self.store.lookup(self.key).samples, 1)

    def test_key_covers_partial_execution_targets_and_preview_mode(self):
        candidate = list(item("unused"))
        candidate[4] = ["1"]
        self.assertNotEqual(item_key(candidate), self.key)
        candidate[4] = ["2"]
        candidate[3] = {"preview_method": "latent2rgb"}
        self.assertNotEqual(item_key(candidate), self.key)

    def test_oom_fences_original_input_and_drains_other_running_jobs(self):
        self.store.record(self.key, 0, 400)
        self.start(0, "first")
        self.start(1, "sibling")
        self.graph_hash.return_value = "b" * 64
        next_key = item_key(item("other graph"))
        self.store.record(next_key, 0, 100)
        self.finish(0, status(error="torch.OutOfMemoryError"))
        self.assertIsNone(self.store.lookup(self.key).peak_mib)
        self.assertEqual(self.store.lookup(next_key).peak_mib, 100)
        self.assertIsNone(self.start(2, "must wait for survivor"))
        self.finish(1, status())
        self.assertIsNotNone(self.queues[2].get(timeout=0))

    def test_client_supplied_cache_fingerprints_do_not_train_or_use_profiles(self):
        self.store.record(self.key, 0, 400)
        self.start(0, "running")
        request = item("injected")
        request[2]["1"]["is_changed"] = ["preseeded"]
        self.queues[1].queue.append(request)
        self.assertIsNone(self.queues[1].get(timeout=0))
        self.finish(0, status(["1"]))
        self.assertIsNotNone(self.queues[1].get(timeout=0))
        self.assertIsNone(self.gates[1].profile_state)
        self.finish(1, status())
        self.assertEqual(self.store.lookup(self.key).samples, 1)

    def test_native_cache_reset_only_for_calibration(self):
        class Executor:
            reset = Mock()
            def execute(self, prompt, prompt_id):
                return prompt_id

        reset_execution_cache_for_calibration(Executor, self.gates[0])
        executor = Executor()
        self.assertIsNotNone(self.start(0, "cold"))
        self.assertEqual(executor.execute({}, "cold"), "cold")
        self.finish(0, status())
        self.start(0, "warm")
        executor.execute({}, "warm")
        executor.reset.assert_called_once()
