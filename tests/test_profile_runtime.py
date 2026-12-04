import enum
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from profile_runtime import REVISION_ENV, core_source_signature, runtime_signature


class Feature(enum.Enum):
    TUNE = "tune"
    FAST = "fast"


class ProfileRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "comfy").mkdir()
        for name in ("nodes.py", "execution.py", "comfy/model_management.py"):
            (self.root / name).write_text("# runtime source")
        self.version = SimpleNamespace(__version__="1.0", __file__=str(self.root / "comfyui_version.py"))
        self.args = SimpleNamespace(port=8200, temp_directory="/tmp/slot0", gpu_only=False, fast={Feature.FAST})
        self.device = SimpleNamespace(uuid="GPU-34367d21-6afb-40b2-b90e-5426f7624467", total_memory=2**34)
        self.cuda = SimpleNamespace(device_count=Mock(return_value=1), current_device=Mock(return_value=0),
                                    get_device_properties=Mock(return_value=self.device))
        self.torch = SimpleNamespace(__version__="2.9", cuda=self.cuda, version=SimpleNamespace(cuda="12.4"))
        modules = {"comfyui_version": self.version, "torch": self.torch, "comfy.cli_args": SimpleNamespace(args=self.args)}
        for patcher in [patch.dict(sys.modules, modules), patch.dict(os.environ, {}, clear=True),
                        patch("profile_runtime._backend_versions", return_value={"triton": "1"})]:
            patcher.start()
            self.addCleanup(patcher.stop)
        core_source_signature.cache_clear()
        self.addCleanup(core_source_signature.cache_clear)

    def test_same_physical_uuid_shares_estimate_across_worker_ordinals_ports_and_temp_paths(self):
        signature = runtime_signature(2)
        self.assertRegex(signature, r"^[0-9a-f]{64}$")
        self.args.port = 8201
        self.args.cuda_device = "0"
        self.args.temp_directory = "/tmp/replacement"
        self.device.uuid = self.device.uuid.removeprefix("GPU-")
        self.assertEqual(runtime_signature(0), signature)
        self.cuda.get_device_properties.assert_called_with(0)

    def test_active_runtime_versions_graph_options_and_revision_invalidate_profile(self):
        base = runtime_signature(2)
        for owner, name, replacement in [
            (self.device, "uuid", "78b88cbf-925a-43b9-8ad1-40930da8d20b"),
            (self.device, "total_memory", 2**35), (self.version, "__version__", "1.1"),
            (self.torch, "__version__", "2.10"), (self.torch.version, "cuda", "13.1"),
            (self.args, "gpu_only", True), (self.args, "fast", {Feature.FAST, Feature.TUNE}),
        ]:
            with self.subTest(name=name), patch.object(owner, name, replacement):
                self.assertNotEqual(runtime_signature(2), base)
        for key in (REVISION_ENV, "PYTORCH_CUDA_ALLOC_CONF"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "changed"}):
                self.assertNotEqual(runtime_signature(2), base)

    def test_updated_core_source_invalidates_profiles_after_restart(self):
        base = runtime_signature(0)
        self.assertIsNotNone(base)
        (self.root / "comfy" / "model_management.py").write_text("# same release, changed code")
        core_source_signature.cache_clear()
        self.assertNotEqual(runtime_signature(0), base)

    def test_unknown_identity_unpinned_device_or_invalid_cli_value_fails_closed(self):
        for owner, name, replacement in [
            (self.cuda, "device_count", lambda: 2), (self.cuda, "current_device", lambda: 1),
            (self.device, "uuid", None), (self.device, "uuid", "00000000-0000-0000-0000-000000000000"),
            (self.device, "total_memory", 0), (self.args, "fast", object()),
            (self.torch.version, "cuda", None), (self.version, "__version__", ""),
        ]:
            with self.subTest(name=name), patch.object(owner, name, replacement):
                self.assertIsNone(runtime_signature(0))
        (self.root / "nodes.py").unlink()
        core_source_signature.cache_clear()
        self.assertIsNone(runtime_signature(0))
