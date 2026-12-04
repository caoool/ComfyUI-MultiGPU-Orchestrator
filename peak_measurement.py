"""Measure the VRAM footprint of one native worker execution on its assigned GPU."""

from __future__ import annotations

import threading


SAMPLE_INTERVAL_SECONDS = 0.05
MIB = 1024 * 1024


class PeakMeasurement:
    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cuda = None
        self._allocator_stats = False
        self._capacity = 0
        self._physical_peak = 0
        self._allocator_peak = 0
        self._outside_allocator_peak = 0
        self._failed = False
        self._result: int | None = None

    @classmethod
    def start(cls) -> PeakMeasurement:
        measurement = cls()
        try:
            import torch

            if not torch.cuda.is_available():
                return measurement
            measurement._cuda = torch.cuda
            # Every worker sees its assigned CUDA device as local ordinal zero.
            used = measurement._used_bytes()
            try:
                torch.cuda.reset_peak_memory_stats(0)
                measurement._allocator_stats = True
            except Exception:
                pass  # Some allocators expose only physical memory telemetry.
            measurement._record(used)
            thread = threading.Thread(target=measurement._poll, name="mgpu-vram-sampler", daemon=True)
            thread.start()
            measurement._thread = thread
        except Exception:
            measurement._failed = True
        return measurement

    def _used_bytes(self) -> int:
        free, total = self._cuda.mem_get_info(0)
        if type(total) is not int or type(free) is not int or total <= 0 or not 0 <= free <= total:
            raise ValueError("invalid CUDA device memory reading")
        if self._capacity and total != self._capacity:
            raise ValueError("CUDA device capacity changed during execution")
        self._capacity = total
        return total - free

    def _record(self, used: int) -> None:
        # Include resident models, cached pools and external backends, even when
        # this execution reuses them without increasing the device's footprint.
        self._physical_peak = max(self._physical_peak, used)
        if self._allocator_stats:
            try:
                stats = self._cuda.memory_stats(0)
                current = max(stats.get("reserved_bytes.all.current", 0), stats.get("allocated_bytes.all.current", 0))
                peak = max(stats.get("reserved_bytes.all.peak", 0), stats.get("allocated_bytes.all.peak", 0))
                self._allocator_peak = max(self._allocator_peak, peak)
                self._outside_allocator_peak = max(self._outside_allocator_peak, used - current)
            except Exception:
                # Keep sampling physical usage if this backend lacks allocator counters.
                self._allocator_stats = False

    def _poll(self) -> None:
        try:
            while not self._stop.wait(SAMPLE_INTERVAL_SECONDS):
                self._record(self._used_bytes())
        except Exception:
            self._failed = True

    def finish(self) -> int | None:
        """Join the sampler and return the observed budget rounded up to MiB."""
        if self._thread is None:
            return self._result
        try:
            # Preserve the footprint before synchronization can release cached
            # pages, and keep polling until asynchronous work completes.
            before_sync = self._used_bytes()
            self._cuda.synchronize(0)
        except Exception:
            self._failed = True
        finally:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if self._failed:
            return None
        try:
            self._record(self._used_bytes())
        except Exception:
            return None
        # The allocator high-water counter captures brief allocations between
        # polls. Charging both component peaks allows for their overlap.
        allocator_budget = min(self._capacity, self._outside_allocator_peak + self._allocator_peak)
        peak = max(before_sync, self._physical_peak, allocator_budget)
        if peak > 0:
            self._result = (peak + MIB - 1) // MIB
        return self._result
