"""Coordinate native ComfyUI worker queues sharing a physical CUDA device."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path


CONFIG_ENV = "COMFYUI_MGPU_ADMISSION_CONFIG"
SESSION_ENV = "COMFYUI_MGPU_ADMISSION_DIR"
GPU_ENV = "COMFYUI_MGPU_ADMISSION_GPU"
SLOT_ENV = "COMFYUI_MGPU_ADMISSION_SLOT"
MARKER_HEADER = "X-Comfy-MGPU-Admission"
DEFAULT_RESERVE_MIB = 2048
RETRY_SECONDS = 0.25


def graph_fingerprint(graph: dict) -> str:
    """Hash executable graph inputs, permitting only known sampler seed variation."""
    normalized = {}
    for node_id, node in graph.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise ValueError("expected a ComfyUI API prompt graph")
        node = {key: value for key, value in node.items() if key != "_meta"}
        seed_key = {"KSampler": "seed", "KSamplerAdvanced": "noise_seed"}.get(node["class_type"])
        inputs = node.get("inputs")
        if seed_key and isinstance(inputs, dict) and type(inputs.get(seed_key)) is int:
            # A link or another JSON value must never collide with a literal seed.
            node["inputs"] = dict(inputs, **{seed_key: 0})
        normalized[node_id] = node
    encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def read_policy(path: Path) -> tuple[int, dict[str, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError("expected an object with a profiles mapping")
    reserve = data.get("reserve_mib", DEFAULT_RESERVE_MIB)
    if type(reserve) is not int or reserve < 0:
        raise ValueError("reserve_mib must be a nonnegative integer")
    peaks = {}
    for fingerprint, profile in data["profiles"].items():
        if not re.fullmatch("[0-9a-f]{64}", fingerprint) or not isinstance(profile, dict):
            raise ValueError("each profile needs a SHA-256 graph fingerprint and a peak_mib")
        peak = profile.get("peak_mib")
        if type(peak) is not int or not 0 < peak < 2**63:
            raise ValueError("peak_mib must be a positive integer")
        peaks[fingerprint] = peak
    return reserve, peaks


class AdmissionSettings:
    def __init__(self, workers_per_gpu: int):
        self.enabled = workers_per_gpu > 1
        if not self.enabled:
            return
        self._session = tempfile.TemporaryDirectory(prefix="comfy-mgpu-")
        self.directory = Path(self._session.name)
        reserve, peaks = DEFAULT_RESERVE_MIB, {}
        if path := os.environ.get(CONFIG_ENV):
            try:
                reserve, peaks = read_policy(Path(path))
            except (OSError, ValueError) as exc:
                logging.error("[ComfyUI-MGPU] Invalid admission policy; using exclusive execution: %s", exc)
        # Every worker, including replacements, must use the same server-owned policy.
        (self.directory / "policy.json").write_text(json.dumps([reserve, peaks]), encoding="utf-8")

    def worker_env(self, gpu: int, slot: int) -> dict[str, str]:
        return {SESSION_ENV: str(self.directory), GPU_ENV: str(gpu), SLOT_ENV: str(slot)}

    def marker(self, gpu: int, slot: int) -> str:
        return f"{self.directory.name}/{gpu}/{slot}"

    def close(self) -> None:
        if self.enabled:
            self._session.cleanup()


def free_vram_mib() -> int | None:
    try:
        import torch

        return int(torch.cuda.mem_get_info(0)[0]) // (1024 * 1024)
    except Exception:
        return None


class GpuAdmission:
    """Serialize decisions per physical GPU; a worker process owns one slot.

    SQLite releases the separate slot write lock on process death. This lets a
    sibling discard a crashed worker's tickets without guessing from a timeout
    or a potentially recycled PID. The databases live on local temporary storage.
    """

    def __init__(self, directory: Path, gpu: int, slot: int, read_free=free_vram_mib):
        self.directory = directory
        self.gpu = gpu
        self.slot = slot
        self.read_free = read_free
        self._lifecycle = threading.Lock()
        self._stopping = False
        self._running = False
        self.reserve, self.peaks = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
        self.database = directory / f"gpu-{gpu}.sqlite"
        self._owner = sqlite3.connect(self._slot_file(slot), timeout=0, check_same_thread=False)
        try:
            self._owner.execute("BEGIN IMMEDIATE")
            with closing(sqlite3.connect(self.database)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS tickets (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, slot INTEGER UNIQUE NOT NULL,
                    prompt_id TEXT NOT NULL, peak INTEGER, running INTEGER NOT NULL DEFAULT 0
                )""")
                db.execute("DELETE FROM tickets WHERE slot = ?", (slot,))
        except BaseException:
            self._owner.close()
            raise

    def _slot_file(self, slot: int) -> Path:
        return self.directory / f"gpu-{self.gpu}-slot-{slot}.lock"

    def _alive(self, slot: int) -> bool:
        with closing(sqlite3.connect(self._slot_file(slot), timeout=0)) as probe:
            try:
                probe.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if str(exc) == "database is locked":
                    return True
                raise
        return False

    def close(self) -> None:
        self._owner.close()

    def shutdown(self) -> None:
        # HTTP cleanup may happen while the native execution thread is still
        # computing. Keep its lease until task_done or process exit.
        with self._lifecycle:
            self._stopping = True
            if not self._running:
                self.close()

    def peak_for(self, graph) -> int | None:
        if self.peaks and isinstance(graph, dict):
            try:
                return self.peaks.get(graph_fingerprint(graph))
            except (TypeError, ValueError, RecursionError):
                pass
        return None

    def acquire(self, prompt_id: str, peak: int | None) -> bool:
        with self._lifecycle:
            if self._stopping or self._running:
                return False
            self._running = self._try_acquire(prompt_id, peak)
            return self._running

    def _try_acquire(self, prompt_id: str, peak: int | None) -> bool:
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for (slot,) in db.execute("SELECT slot FROM tickets WHERE slot != ?", (self.slot,)).fetchall():
                if not self._alive(slot):
                    db.execute("DELETE FROM tickets WHERE slot = ?", (slot,))
            # A canceled or superseded head loses its FIFO position.
            db.execute("DELETE FROM tickets WHERE slot = ? AND prompt_id != ?", (self.slot, prompt_id))
            db.execute("INSERT OR IGNORE INTO tickets (slot, prompt_id, peak) VALUES (?, ?, ?)",
                       (self.slot, prompt_id, peak))
            first = db.execute("SELECT slot FROM tickets WHERE running = 0 ORDER BY sequence LIMIT 1").fetchone()
            if first != (self.slot,):
                return False
            active = [row[0] for row in db.execute("SELECT peak FROM tickets WHERE running = 1")]
            if active:
                if peak is None or None in active:
                    return False
                free = self.read_free()
                # Charge every full peak even if some allocations already appear
                # in the free reading. Never depend on current idle allocations.
                if free is None or free < self.reserve + peak + sum(active):
                    return False
            db.execute("UPDATE tickets SET running = 1 WHERE slot = ?", (self.slot,))
            return True

    def release(self) -> None:
        with self._lifecycle:
            if self._stopping:
                self.close()
            else:
                with closing(sqlite3.connect(self.database)) as db, db:
                    db.execute("DELETE FROM tickets WHERE slot = ?", (self.slot,))
            self._running = False


def gate_prompt_queue(queue, gate: GpuAdmission) -> None:
    """Wrap one native queue before its single execution thread starts."""
    if not all(hasattr(queue, name) for name in ("queue", "not_empty", "get", "task_done")):
        raise RuntimeError("unsupported ComfyUI PromptQueue")
    native_get = queue.get
    native_done = queue.task_done
    ticket_item = None
    peak = None
    running_id = None

    def get(timeout=None):
        nonlocal ticket_item, peak, running_id
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with queue.not_empty:
                candidate = queue.queue[0] if queue.queue else None
                if candidate is None and ticket_item is None:
                    # Preserve native wakeups for unload/free-memory flags.
                    queue.not_empty.wait(timeout=timeout)
                    candidate = queue.queue[0] if queue.queue else None
                    if candidate is None and timeout is not None:
                        return None
            # Sampling, disk access and admission waits are outside the queue
            # mutex. Pending jobs stay visible and can be canceled or reordered.
            if candidate is None:
                if ticket_item is not None:
                    gate.release()
                    ticket_item = None
                continue
            if ticket_item is not candidate:
                if ticket_item is not None:
                    gate.release()
                peak = gate.peak_for(candidate[2])
                ticket_item = candidate
            if gate.acquire(str(candidate[1]), peak):
                with queue.not_empty:
                    if queue.queue and queue.queue[0] is candidate:
                        result = native_get(timeout=0)
                        running_id = result[1]
                        return result
                gate.release()
                ticket_item = None
                continue
            remaining = RETRY_SECONDS if deadline is None else min(RETRY_SECONDS, deadline - time.monotonic())
            if remaining <= 0:
                return None
            with queue.not_empty:
                queue.not_empty.wait(timeout=remaining)
                if timeout is not None and (time.monotonic() >= deadline or getattr(queue, "flags", None)):
                    return None

    def task_done(item_id, *args, **kwargs):
        nonlocal ticket_item, running_id
        try:
            return native_done(item_id, *args, **kwargs)
        finally:
            if item_id == running_id:
                gate.release()
                ticket_item = None
                running_id = None

    queue.get = get
    queue.task_done = task_done


def install_worker_admission(server) -> GpuAdmission:
    directory = Path(os.environ[SESSION_ENV])
    gpu, slot = int(os.environ[GPU_ENV]), int(os.environ[SLOT_ENV])
    gate = GpuAdmission(directory, gpu, slot)
    gate_prompt_queue(server.prompt_queue, gate)
    marker = f"{directory.name}/{gpu}/{slot}"

    async def mark_queue(request, response):
        if request.path in {"/queue", "/system_stats"}:
            response.headers[MARKER_HEADER] = marker

    async def close_gate(_app):
        await asyncio.to_thread(gate.shutdown)

    server.app.on_response_prepare.append(mark_queue)
    server.app.on_cleanup.append(close_gate)
    return gate


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fingerprint a ComfyUI API-format graph or /prompt request body")
    parser.add_argument("command", choices=["fingerprint"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.file.read_text(encoding="utf-8"))
        print(graph_fingerprint(data.get("prompt", data)))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
