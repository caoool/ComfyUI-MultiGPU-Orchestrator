import asyncio
import heapq
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from admission import (
    CONFIG_ENV, GpuAdmission, gate_prompt_queue, graph_fingerprint, install_worker_admission, read_policy,
)
from orchestrator import MultiGpuOrchestrator, WorkerState, create_direct_prompt_routing_middleware


def graph(seed=1, width=512):
    return {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": 512}},
        "2": {"class_type": "KSampler", "inputs": {"seed": seed, "latent_image": ["1", 0]}},
    }


class NativeQueue:
    def __init__(self):
        self.not_empty = threading.Condition(threading.RLock())
        self.queue = []
        self.running = {}
        self.counter = 0

    def get(self, timeout=None):
        with self.not_empty:
            item = heapq.heappop(self.queue)
            self.counter += 1
            self.running[self.counter] = item
            return item, self.counter

    def task_done(self, item_id):
        del self.running[item_id]


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.fingerprint = graph_fingerprint(graph())
        (self.directory / "policy.json").write_text(json.dumps([100, {self.fingerprint: 400}]))

    def gate(self, slot, free=1000, gpu=0):
        gate = GpuAdmission(self.directory, gpu, slot, read_free=lambda: free)
        self.addCleanup(gate.close)
        return gate

    def test_only_sampler_literal_seeds_and_titles_are_normalized(self):
        titled = graph(seed=999)
        titled["1"]["_meta"] = {"title": "new title"}
        self.assertEqual(graph_fingerprint(titled), self.fingerprint)
        self.assertNotEqual(graph_fingerprint(graph(width=2048)), self.fingerprint)
        self.assertNotEqual(graph_fingerprint(graph(seed=["1", 0])), self.fingerprint)
        custom = {"2": {"class_type": "CustomNode", "inputs": {"seed": 1}}}
        original = graph_fingerprint(custom)
        custom["2"]["inputs"]["seed"] = 2
        self.assertNotEqual(graph_fingerprint(custom), original)

    def test_unknown_and_unmeasured_jobs_run_exclusively(self):
        primary = self.gate(0)
        sibling = self.gate(1, free=None)
        independent = self.gate(0, gpu=1)
        self.assertTrue(primary.acquire("first", None))
        self.assertTrue(independent.acquire("other-gpu", None))
        self.assertFalse(sibling.acquire("second", 400))
        primary.release()
        self.assertTrue(sibling.acquire("second", 400))
        self.assertFalse(primary.acquire("unknown", None))
        primary.release()
        # Even a known second graph needs live telemetry.
        primary.read_free = lambda: None
        self.assertFalse(primary.acquire("known", 400))
        sibling.release()
        self.assertTrue(primary.acquire("known", 400))

    def test_simultaneous_admissions_reserve_every_inflight_peak(self):
        gates = [self.gate(slot, free=900) for slot in range(3)]
        barrier = threading.Barrier(3)

        def run(gate):
            barrier.wait(timeout=5)
            return gate.acquire(str(gate.slot), 400)

        with ThreadPoolExecutor(max_workers=3) as pool:
            allowed = list(pool.map(run, gates))
        self.assertEqual(allowed.count(True), 2)
        blocked = gates[allowed.index(False)]
        gates[allowed.index(True)].release()
        self.assertTrue(blocked.acquire(str(blocked.slot), 400))

    def test_exclusive_waiter_is_not_starved_by_new_profiled_jobs(self):
        first, older, newer = (self.gate(slot) for slot in range(3))
        self.assertTrue(first.acquire("a", 400))
        self.assertFalse(older.acquire("b", None))
        self.assertFalse(newer.acquire("c", 400))
        first.release()
        self.assertFalse(newer.acquire("c", 400))
        self.assertTrue(older.acquire("b", None))
        older.release()
        self.assertTrue(newer.acquire("c", 400))

    def test_kernel_releases_crashed_worker_reservation(self):
        script = (
            "import os, sys\nfrom pathlib import Path\nfrom admission import GpuAdmission\n"
            "gate = GpuAdmission(Path(sys.argv[1]), 0, 1)\n"
            "assert gate.acquire('crashed', None)\nos._exit(0)"
        )
        subprocess.run([sys.executable, "-c", script, str(self.directory)], cwd=ROOT, check=True, timeout=10)
        self.assertTrue(self.gate(0).acquire("next", None))

    def test_worker_http_shutdown_retains_its_inflight_lease(self):
        first, second = self.gate(0), self.gate(1)
        self.assertTrue(first.acquire("running", None))
        first.shutdown()
        self.assertFalse(second.acquire("next", 400))
        first.release()
        self.assertTrue(second.acquire("next", 400))
        self.assertFalse(first.acquire("late", None))

    def test_waiting_prompt_stays_pending_and_can_be_canceled_or_reprioritized(self):
        first, second = self.gate(0), self.gate(1)
        self.assertTrue(first.acquire("first", None))
        queue = NativeQueue()
        gate_prompt_queue(queue, second)
        original = (1, "original", graph())
        queue.queue.append(original)
        self.assertIsNone(queue.get(timeout=0))
        self.assertEqual(queue.queue, [original])
        self.assertFalse(queue.running)
        # Delete the waiting prompt and use the same client-provided ID for a
        # graph with different input dimensions.
        replacement = (1, "original", graph(width=2048))
        queue.queue[:] = [replacement]
        first.release()
        item, item_id = queue.get(timeout=0)
        self.assertIs(item, replacement)
        self.assertFalse(first.acquire("next", 400))
        queue.task_done(item_id)
        self.assertTrue(first.acquire("next", 400))

    def test_queue_head_is_rechecked_after_sampling_with_mutex_released(self):
        first = self.gate(0)
        self.assertTrue(first.acquire("running", 400))
        queue = NativeQueue()
        second = self.gate(1)
        original = (1, "pending", graph())
        replacement = (1, "replacement", graph(width=4096))
        queue.queue.append(original)

        def sample():
            def cancel_and_replace():
                with queue.not_empty:
                    queue.queue[:] = [replacement]
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(cancel_and_replace).result(timeout=2)
            return 1000

        second.read_free = sample
        gate_prompt_queue(queue, second)
        self.assertIsNone(queue.get(timeout=0))
        self.assertFalse(queue.running)
        self.assertEqual(queue.queue, [replacement])
        first.release()
        self.assertEqual(queue.get(timeout=0)[0], replacement)

    def test_invalid_profile_cannot_lower_the_reservation(self):
        for peak in [0, -1, True, "400"]:
            path = self.directory / "invalid.json"
            path.write_text(json.dumps({"profiles": {self.fingerprint: {"peak_mib": peak}}}))
            with self.assertRaises(ValueError):
                read_policy(path)


class AdmissionProxyTests(unittest.IsolatedAsyncioTestCase):
    def make_orchestrator(self):
        with patch.dict(os.environ, {"COMFYUI_MGPU_WORKERS_PER_GPU": "2", CONFIG_ENV: ""}):
            orchestrator = MultiGpuOrchestrator(SimpleNamespace())
        self.addCleanup(orchestrator.admission.close)
        return orchestrator

    @staticmethod
    async def empty_queue(_request):
        return web.json_response({"queue_pending": [], "queue_running": []})

    async def test_multiworker_probes_require_installed_gate_and_never_fallback(self):
        orchestrator = self.make_orchestrator()
        app = web.Application()
        app.router.add_get("/queue", self.empty_queue)
        worker = WorkerState(gpu_index=0, port=9000, url="")
        orchestrator._started = True
        orchestrator.workers = [worker]
        async with TestServer(app) as upstream:
            worker.url = str(upstream.make_url("")).rstrip("/")
            await orchestrator._ensure_session()
            self.addAsyncCleanup(orchestrator._session.close)
            await orchestrator.refresh_worker_queue(worker)
            self.assertFalse(worker.healthy)
            self.assertIn("admission gate", worker.error)
            primary = web.Application(middlewares=[create_direct_prompt_routing_middleware(orchestrator)])
            fallback = AsyncMock(return_value=web.json_response({"bypassed": True}))
            primary.router.add_post("/prompt", fallback)
            async with TestClient(TestServer(primary)) as client:
                response = await client.post("/prompt", json={"prompt": graph()})
                self.assertEqual(response.status, 424)
                self.assertEqual((await response.json())["error"]["type"], "mgpu_no_worker")
                fallback.assert_not_awaited()

    async def test_health_probe_accepts_this_slots_gate_marker(self):
        orchestrator = self.make_orchestrator()
        server = SimpleNamespace(app=web.Application(), prompt_queue=NativeQueue())
        with patch.dict(os.environ, orchestrator.admission.worker_env(0, 1)):
            self.addCleanup(install_worker_admission(server).close)
        server.app.router.add_get("/queue", self.empty_queue)
        async with TestServer(server.app) as upstream:
            worker = WorkerState(gpu_index=0, port=9000, url=str(upstream.make_url("")).rstrip("/"), slot_index=1)
            await orchestrator._ensure_session()
            self.addAsyncCleanup(orchestrator._session.close)
            await orchestrator.refresh_worker_queue(worker)
            self.assertTrue(worker.healthy, worker.error)
            worker.slot_index = 0
            await orchestrator.refresh_worker_queue(worker)
            self.assertFalse(worker.healthy)

    async def test_concurrent_submissions_use_idle_physical_gpus_before_siblings(self):
        orchestrator = self.make_orchestrator()
        orchestrator._started = True
        orchestrator.workers = [
            WorkerState(gpu_index=gpu, slot_index=slot, port=9000 + gpu * 2 + slot, url="", status="healthy")
            for gpu in (0, 1) for slot in (0, 1)
        ]
        posted = []
        counts = {worker.worker_id: 0 for worker in orchestrator.workers}

        async def refresh():
            for worker in orchestrator.workers:
                worker.pending = counts[worker.worker_id]

        async def post(worker, route, payload):
            posted.append(worker.worker_id)
            await asyncio.sleep(0.01)
            counts[worker.worker_id] += 1
            return SimpleNamespace(status=200, headers={}, read=AsyncMock(
                return_value=json.dumps({"prompt_id": payload["prompt_id"]}).encode()))

        orchestrator.refresh_queues = refresh
        orchestrator.refresh_worker_queue = AsyncMock()
        orchestrator._post_worker = post
        requests = [SimpleNamespace(json=AsyncMock(return_value={"prompt": graph()})) for _ in range(4)]
        responses = await asyncio.gather(*(orchestrator.proxy_prompt(req) for req in requests))
        self.assertEqual([response.status for response in responses], [200] * 4)
        self.assertEqual(set(posted[:2]), {"0-0", "1-0"})
        self.assertEqual(set(posted), {"0-0", "0-1", "1-0", "1-1"})

    async def test_uncertain_post_is_not_replayed_on_another_slot_or_respawn(self):
        orchestrator = self.make_orchestrator()
        orchestrator._started = True
        orchestrator.workers = [
            WorkerState(gpu_index=0, slot_index=slot, port=9000 + slot, url="", status="healthy") for slot in (0, 1)
        ]
        orchestrator.refresh_queues = AsyncMock()
        orchestrator._post_worker = AsyncMock(side_effect=ConnectionResetError("response lost"))
        fallback = AsyncMock()
        response = await orchestrator.proxy_prompt(SimpleNamespace(json=AsyncMock(return_value={"prompt": graph()})), fallback)
        self.assertEqual(response.status, 502)
        prompt_id = json.loads(response.text)["prompt_id"]
        self.assertTrue(prompt_id)
        self.assertEqual(orchestrator._post_worker.await_count, 1)
        fallback.assert_not_awaited()
        worker = orchestrator.workers[0]
        worker.pending_prompt_payloads[prompt_id] = {"prompt": graph()}
        await orchestrator._requeue_worker_pending_prompts(worker)
        self.assertEqual(orchestrator._post_worker.await_args.args[2]["prompt_id"], prompt_id)
        self.assertFalse(worker.pending_prompt_payloads)
