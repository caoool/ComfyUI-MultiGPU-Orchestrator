import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from worker_output import isolate_worker_outputs


class WorkerOutputTest(unittest.TestCase):
    def test_same_prefix_gets_distinct_shared_readable_paths(self):
        with tempfile.TemporaryDirectory() as base:
            shared = Path(base, "output").resolve()
            temp = Path(base, "temp").resolve()

            def allocate(prefix, root, width=0, height=0):
                dest = Path(root) / Path(prefix).parent
                dest.mkdir(parents=True, exist_ok=True)
                return str(dest), Path(prefix).name, 1, str(Path(prefix).parent), prefix

            for slot in ("0-0", "0-1"):
                paths = SimpleNamespace(get_save_image_path=allocate, get_output_directory=lambda: str(shared))
                isolate_worker_outputs(paths, slot)
                folder, name, _, subfolder, _ = paths.get_save_image_path("mesh/result", str(shared))
                self.assertEqual(shared / subfolder, Path(folder))
                self.assertEqual(Path(folder), shared / "mgpu" / slot / "mesh")
                self.assertEqual(name, "result")
                self.assertEqual(paths.get_save_image_path("tmp/file", str(temp)), allocate("tmp/file", str(temp)))
