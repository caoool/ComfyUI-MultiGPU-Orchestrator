import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from orchestrator import (
    MultiGpuOrchestrator,
    WorkerState,
    configure_worker_temp_inputs,
    cuda_device_selector,
    discover_cuda_devices,
)


class WorkerSlotTests(unittest.IsolatedAsyncioTestCase):
    def test_masked_cuda_devices_keep_original_selectors_and_reject_hidden_devices(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2))
        with patch.dict(sys.modules, {"torch": torch}):
            for mask, allowed, selectors in (
                ("4,2", [4, 2], ["4", "2"]),
                ("GPU-bbbb,GPU-aaaa", [0, 1], ["GPU-bbbb", "GPU-aaaa"]),
            ):
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask, "COMFYUI_MGPU_DEVICES": ""}):
                    self.assertEqual(discover_cuda_devices(), allowed)
                    self.assertEqual([cuda_device_selector(gpu) for gpu in allowed], selectors)
                    os.environ["COMFYUI_MGPU_DEVICES"] = "8"
                    with self.assertRaisesRegex(ValueError, "outside CUDA_VISIBLE_DEVICES"):
                        discover_cuda_devices()
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-aaa,GPU-aaaa"}):
                with self.assertRaisesRegex(ValueError, "overlapping GPU UUID"):
                    discover_cuda_devices()

    async def test_start_assigns_each_slot_its_gpu_port_logs_and_temp_directory(self):
        with tempfile.TemporaryDirectory() as root:
            primary_temp = Path(root) / "temp"
            folder_paths = SimpleNamespace(get_temp_directory=lambda: str(primary_temp))
            env = {
                "COMFYUI_MGPU_DEVICES": "1,0,1",
                "COMFYUI_MGPU_WORKERS_PER_GPU": "2",
                "COMFYUI_MGPU_LOG_DIR": str(Path(root) / "logs"),
                "COMFYUI_MGPU_WORKER_FLAGS": "--cuda-device 9",
            }
            with (
                patch.dict(os.environ, env),
                patch.dict(sys.modules, {"folder_paths": folder_paths}),
                patch("orchestrator.find_free_port", side_effect=[9100, 9100, 9101, 9102, 9103]),
                patch("orchestrator.cuda_device_uuid", side_effect=lambda gpu: f"test-{gpu}"),
                patch("orchestrator.subprocess.Popen", return_value=SimpleNamespace(stdout=None, pid=30)) as popen,
            ):
                orchestrator = MultiGpuOrchestrator(SimpleNamespace())
                self.addCleanup(orchestrator.admission.close)
                orchestrator._ensure_session = AsyncMock()
                orchestrator._wait_for_worker = AsyncMock()
                orchestrator._load_comfy_args = Mock(return_value=None)
                await orchestrator.start()

            workers = orchestrator.workers
            self.assertEqual([w.worker_id for w in workers], ["1-0", "0-0", "1-1", "0-1"])
            self.assertEqual([w.port for w in workers], [9100, 9101, 9102, 9103])
            for worker, call in zip(workers, popen.call_args_list):
                self.assertEqual(worker.public_dict()["gpu_uuid"], f"test-{worker.gpu_index}")
                self.assertEqual(worker.temp_directory, primary_temp / f"mgpu-{worker.worker_id}")
                self.assertTrue(Path(worker.log_path).is_file())
                argv = call.args[0]
                device_options = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--cuda-device"]
                self.assertEqual(device_options[-1], str(worker.gpu_index))
                self.assertEqual(argv[argv.index("--temp-directory") + 1], str(worker.temp_directory))
                self.assertEqual(call.kwargs["env"]["COMFYUI_MGPU_WORKER_ID"], worker.worker_id)
                self.assertEqual(call.kwargs["env"]["COMFYUI_MGPU_GPU_INDEX"], str(worker.gpu_index))
            self.assertEqual(len({w.log_path for w in workers}), len(workers))

    async def test_stop_restart_and_logs_select_only_the_requested_slot(self):
        with tempfile.TemporaryDirectory() as temp:
            workers = [WorkerState(0, 9010 + slot, "http://worker", slot_index=slot, status="healthy")
                       for slot in range(2)]
            for worker in workers:
                path = Path(temp) / worker.worker_id
                path.write_text(worker.worker_id, encoding="utf-8")
                worker.log_path = str(path)
            orchestrator = MultiGpuOrchestrator(SimpleNamespace())
            orchestrator.workers = workers
            orchestrator._ensure_session = AsyncMock()
            orchestrator._start_worker_with_retry = AsyncMock(return_value=True)
            orchestrator._connect_worker_to_registered_clients = AsyncMock()

            self.assertIs(await orchestrator.stop_worker("0-1"), workers[1])
            self.assertEqual(workers[0].status, "healthy")
            result = json.loads((await orchestrator.worker_log_response("0-1", None)).text)
            self.assertEqual((result["worker_id"], result["content"]), ("0-1", "0-1"))
            self.assertEqual(json.loads((await orchestrator.worker_log_response("0", None)).text)["content"], "0-0")
            self.assertIs(await orchestrator.restart_worker("0-1"), workers[1])
            orchestrator._start_worker_with_retry.assert_awaited_once_with(workers[1], prefer_existing_port=False)
            self.assertIsNone(await orchestrator.stop_worker("0-2"))

    async def test_client_retries_a_failed_sibling_bridge(self):
        orchestrator = MultiGpuOrchestrator(SimpleNamespace(send=AsyncMock()))
        orchestrator.workers = [WorkerState(2, 9010 + slot, "http://worker", slot_index=slot, status="healthy")
                                for slot in range(2)]
        orchestrator.start = AsyncMock()
        orchestrator.refresh_queues = AsyncMock()
        orchestrator.ensure_bridge = AsyncMock(side_effect=[True, False, True])
        result = await orchestrator.connect_client("browser")
        self.assertEqual(orchestrator.ensure_bridge.await_args_list[-1].args, (orchestrator.workers[1], "browser"))
        self.assertEqual(result["connected_worker_ids"], ["2-0", "2-1"])
        self.assertEqual(result["connected_workers"], [2])

    async def test_temp_metadata_resolves_the_same_filename_to_distinct_worker_files(self):
        descriptor = {"filename": "preview.png", "type": "temp", "subfolder": "previews"}
        outputs = {"1": {"images": [descriptor]}}

        async def history(_request):
            return web.json_response({"prompt": {"outputs": outputs}})

        app = web.Application()
        app.router.add_get("/history", history)
        async with TestServer(app) as server:
            prompt_server = SimpleNamespace(send=AsyncMock())
            orchestrator = MultiGpuOrchestrator(prompt_server)
            await orchestrator._ensure_session()
            self.addAsyncCleanup(orchestrator.close)
            for slot in range(2):
                worker = WorkerState(0, server.port, str(server.make_url("/")).rstrip("/"), slot_index=slot)
                worker.temp_directory = Path("primary-temp") / f"mgpu-{worker.worker_id}"
                payload = await orchestrator._worker_history(worker)
                subfolder = f"mgpu-{worker.worker_id}/temp/previews"
                self.assertEqual(payload["prompt"]["outputs"]["1"]["images"][0]["subfolder"], subfolder)
                await orchestrator._forward_ws_text(worker, "client", json.dumps({
                    "type": "executed", "data": {"output": outputs["1"]},
                }))
                event = prompt_server.send.await_args.args[1]
                self.assertEqual(event["output"]["images"][0]["subfolder"], subfolder)

    def test_annotated_temp_inputs_resolve_in_the_shared_primary_tree(self):
        folder_paths = SimpleNamespace(annotated_filepath=lambda name: (name[:-7], "slot-temp")
                                       if name.endswith("[temp]") else (name, "inputs"))
        with patch.dict(os.environ, {"COMFYUI_MGPU_PRIMARY_TEMP_DIRECTORY": "shared-temp"}), \
             patch.dict(sys.modules, {"folder_paths": folder_paths}):
            configure_worker_temp_inputs()
        name = "mgpu-0-1/temp/preview.png"
        self.assertEqual(folder_paths.annotated_filepath(name + " [temp]"), (name, "shared-temp"))
        self.assertEqual(folder_paths.annotated_filepath("uploaded.png"), ("uploaded.png", "inputs"))
