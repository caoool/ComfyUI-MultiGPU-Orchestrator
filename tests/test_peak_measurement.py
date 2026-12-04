import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from peak_measurement import MIB, PeakMeasurement


class PeakMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.mem_get_info.return_value = (91 * MIB, 100 * MIB)
        self.cuda.memory_stats.return_value = {}
        self.enter_patch(patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=self.cuda)}))

    def enter_patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def measure(self):
        measurement = PeakMeasurement.start()
        self.addCleanup(measurement.finish)
        return measurement

    def test_native_peak_between_polls_counts_resident_memory_and_rounds_up(self):
        self.cuda.memory_stats.return_value = {
            "reserved_bytes.all.current": 7 * MIB,
            "reserved_bytes.all.peak": 7 * MIB,
        }
        measurement = self.measure()
        # The allocator grew briefly; by the end device usage is back at 9 MiB.
        self.cuda.memory_stats.return_value["reserved_bytes.all.peak"] = 14 * MIB + 1
        self.assertEqual(measurement.finish(), 17)
        self.cuda.reset_peak_memory_stats.assert_called_once_with(0)
        self.cuda.synchronize.assert_called_once_with(0)
        self.assertTrue(all(args == call(0) for args in self.cuda.mem_get_info.call_args_list))
        self.assertTrue(all(args == call(0) for args in self.cuda.memory_stats.call_args_list))
        self.assertEqual(measurement.finish(), 17)

    def test_external_device_spike_is_sampled_without_allocator_support(self):
        self.enter_patch(patch("peak_measurement.SAMPLE_INTERVAL_SECONDS", 0.001))
        main = threading.current_thread()
        sampled = threading.Event()
        self.cuda.reset_peak_memory_stats.side_effect = RuntimeError("unsupported allocator")

        def read_free(_device):
            if threading.current_thread() is main:
                return 91 * MIB, 100 * MIB
            sampled.set()
            return 23 * MIB - 1, 100 * MIB

        self.cuda.mem_get_info.side_effect = read_free
        measurement = self.measure()
        self.assertTrue(sampled.wait(timeout=2))
        thread = measurement._thread
        self.assertEqual(measurement.finish(), 78)
        self.assertFalse(thread.is_alive())
        self.cuda.memory_stats.assert_not_called()

    def test_zero_or_unavailable_allocator_stats_preserve_warm_device_footprint(self):
        for stats in [{"reserved_bytes.all.peak": 0}, RuntimeError("unsupported")]:
            with self.subTest(stats=stats):
                self.cuda.memory_stats.side_effect = lambda _device: stats
                if isinstance(stats, Exception):
                    self.cuda.memory_stats.side_effect = stats
                self.assertEqual(self.measure().finish(), 9)

    def test_capture_before_synchronization_releases_pages(self):
        measurement = self.measure()
        self.cuda.mem_get_info.return_value = 40 * MIB, 100 * MIB

        def synchronize(_device):
            self.cuda.mem_get_info.return_value = 91 * MIB, 100 * MIB

        self.cuda.synchronize.side_effect = synchronize
        self.assertEqual(measurement.finish(), 60)

    def test_no_cpu_substitute_or_profile_for_unreadable_device(self):
        self.cuda.is_available.return_value = False
        self.assertIsNone(self.measure().finish())
        self.cuda.mem_get_info.assert_not_called()
        self.cuda.is_available.return_value = True
        self.cuda.mem_get_info.side_effect = RuntimeError("CUDA unavailable")
        self.assertIsNone(self.measure().finish())
        self.cuda.reset_peak_memory_stats.assert_not_called()

    def test_invalid_read_or_failed_synchronization_discards_the_run(self):
        measurement = self.measure()
        self.cuda.mem_get_info.return_value = 101 * MIB, 100 * MIB
        self.assertIsNone(measurement.finish())
        self.cuda.mem_get_info.return_value = 91 * MIB, 100 * MIB
        measurement = self.measure()
        self.cuda.synchronize.side_effect = RuntimeError("device lost")
        thread = measurement._thread
        self.assertIsNone(measurement.finish())
        self.assertFalse(thread.is_alive())

    def test_missing_sample_in_middle_discards_partial_profile(self):
        self.enter_patch(patch("peak_measurement.SAMPLE_INTERVAL_SECONDS", 0.001))
        main = threading.current_thread()
        failed = threading.Event()

        def read_free(_device):
            if threading.current_thread() is main:
                return 91 * MIB, 100 * MIB
            failed.set()
            raise RuntimeError("device telemetry interrupted")

        self.cuda.mem_get_info.side_effect = read_free
        measurement = self.measure()
        self.assertTrue(failed.wait(timeout=2))
        self.assertIsNone(measurement.finish())
