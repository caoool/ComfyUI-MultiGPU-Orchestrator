import copy
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from PIL import Image
except ImportError:
    Image = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auto_profile_key import auto_profile_key


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class ProfileFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()

        def annotated(name):
            for label, directory in (("input", self.input), ("output", self.output)):
                suffix = f" [{label}]"
                if name.endswith(suffix):
                    return name[:-len(suffix)], directory
            return name, None

        def image_path(name):
            relative, base = annotated(name)
            return str((base or self.input) / relative)

        def model_path(category, name):
            return str(self.root / category / name)

        folders = SimpleNamespace(annotated_filepath=annotated, get_input_directory=lambda: self.input,
                                  get_annotated_filepath=image_path, get_full_path_or_raise=model_path)
        self.registry = {}
        for kind in ("KSampler", "LoadImage", "PreviewImage", "CLIPLoader", "SamplerCustom", "RandomNoise"):
            self.registry[kind] = type(kind, (), {"__module__": "nodes"})
        for kind in ("EmptyImage", "VAEDecodeHunyuan3D", "VoxelToMesh", "ImageOnlyCheckpointLoader",
                     "SaveGLB", "Trellis2ShapeStage", "TripoSplatPreprocessImage", "RemoveBackground"):
            self.registry[kind] = type(kind, (), {"RELATIVE_PYTHON_MODULE": "comfy_extras.nodes_example"})
        nodes = SimpleNamespace(NODE_CLASS_MAPPINGS=self.registry, LoadImage=self.registry["LoadImage"])
        mock = patch.dict(sys.modules, {"nodes": nodes, "folder_paths": folders})
        mock.start()
        self.addCleanup(mock.stop)


class ProfileKeys(ProfileFixture):
    def test_standard_sampler_seed_and_metadata(self):
        graph = {"1": node("EmptyImage", width=64, height=64),
                 "2": node("KSampler", seed=42), "3": node("PreviewImage", images=["1", 0])}
        original = copy.deepcopy(graph)
        key = auto_profile_key(graph)
        self.assertRegex(key, r"^[a-f0-9]{64}$")
        self.assertEqual(graph, original)
        graph["2"]["inputs"]["seed"] = 12345
        graph["1"]["_meta"] = {"title": "caption", "peak_mib": 1}
        self.assertEqual(key, auto_profile_key(graph))
        graph["1"]["inputs"]["width"] = 512
        self.assertNotEqual(key, auto_profile_key(graph))
        graph["1"]["inputs"]["width"] = 64
        graph["2"]["inputs"]["seed"] = ["1", 0]
        self.assertNotEqual(key, auto_profile_key(graph))
        graph = {"1": node("RandomNoise", noise_seed=4)}
        key = auto_profile_key(graph)
        self.assertIsNotNone(key)
        graph["1"]["inputs"]["noise_seed"] = 5
        self.assertNotEqual(key, auto_profile_key(graph))

    def test_model_replacement_and_device(self):
        category = self.root / "text_encoders"
        category.mkdir()
        path = category / "clip.safetensors"
        path.write_bytes(b"test")
        graph = {"1": node("CLIPLoader", clip_name=path.name, device="default")}
        old = auto_profile_key(graph)
        self.assertIsNotNone(old)
        replacement = category / "new"
        replacement.write_bytes(b"test")
        replacement.replace(path)
        new = auto_profile_key(graph)
        self.assertIsNotNone(new)
        self.assertNotEqual(old, new)
        graph["1"]["inputs"]["device"] = "cuda:1"
        self.assertIsNone(auto_profile_key(graph))
        graph["1"]["inputs"]["device"] = "cpu"
        path.unlink()
        self.assertIsNone(auto_profile_key(graph))

    def test_nonlocal_unregistered_and_custom_implementations(self):
        for kind in ("MeshAxiomImageToMesh", "Sprint3DImageToMesh", "LATO2Remesh", "Load3DAdvanced",
                     "LoadVideo", "Unregistered", "RemoteImage", "LoadImageMask"):
            self.registry[kind] = type(kind, (), {})
            self.assertIsNone(auto_profile_key({"1": node(kind)}), kind)
        self.registry["EmptyImage"] = type("Replacement", (), {"RELATIVE_PYTHON_MODULE": "custom_nodes.images"})
        self.assertIsNone(auto_profile_key({"1": node("EmptyImage", width=64, height=64)}))
        for graph in (None, {}, {"1": None}, {"1": {"class_type": "PreviewImage", "inputs": []}}):
            self.assertIsNone(auto_profile_key(graph))


@unittest.skipUnless(Image, "image profile tests require ComfyUI's Pillow dependency")
class ImageProfileKeys(ProfileFixture):
    def test_executor_cache_field_does_not_change_a_verified_upload_key(self):
        path = self.input / "upload.png"
        Image.new("RGB", (8, 8)).save(path)
        graph = {"1": node("LoadImage", image=path.name)}
        before = auto_profile_key(graph)
        self.assertIsNotNone(before)
        graph["1"]["is_changed"] = ["executor-generated-file-hash"]
        self.assertEqual(before, auto_profile_key(graph))
        Image.new("RGB", (12, 8)).save(path)
        self.assertNotEqual(before, auto_profile_key(graph))

    def test_hunyuan_equal_shape_and_distinct_header_or_voxel_settings(self):
        path = self.input / "one.png"
        Image.new("RGB", (8, 12), "white").save(path)
        Image.new("RGB", (8, 12), "black").save(self.output / "two.png")
        category = self.root / "checkpoints"
        category.mkdir()
        (category / "hunyuan.safetensors").write_bytes(b"checkpoint")
        graph = {"1": node("LoadImage", image=path.name),
                 "2": node("ImageOnlyCheckpointLoader", ckpt_name="hunyuan.safetensors"),
                 "3": node("KSampler", seed=42),
                 "4": node("VAEDecodeHunyuan3D", num_chunks=8000, octree_resolution=128),
                 "5": node("VoxelToMesh", voxel=["4", 0]), "6": node("SaveGLB", mesh=["5", 0])}
        key = auto_profile_key(graph)
        self.assertIsNotNone(key)
        graph["1"]["inputs"]["image"] = "two.png [output]"
        graph["3"]["inputs"]["seed"] = 12
        self.assertEqual(key, auto_profile_key(graph))
        graph["4"]["inputs"]["octree_resolution"] = 256
        self.assertNotEqual(key, auto_profile_key(graph))
        graph["4"]["inputs"]["octree_resolution"] = 128
        graph["1"]["inputs"]["image"] = "one.png [input]"
        for mode, size, fmt, orientation in (("RGB", (8, 11), "PNG", 1), ("RGBA", (8, 12), "PNG", 1),
                                             ("RGB", (8, 12), "JPEG", 1), ("RGB", (8, 12), "PNG", 6)):
            exif = Image.Exif()
            exif[274] = orientation
            variant = path.with_suffix(".jpg" if fmt == "JPEG" else ".png")
            Image.new(mode, size).save(variant, format=fmt, exif=exif)
            graph["1"]["inputs"]["image"] = variant.name
            other = auto_profile_key(graph)
            self.assertIsNotNone(other)
            self.assertNotEqual(key, other, (mode, size, fmt, orientation))

    def test_sparse_or_foreground_dependent_paths_require_exact_content_and_seed(self):
        path = self.input / "upload.png"
        Image.new("RGB", (16, 16), "red").save(path)
        (self.input / "copy.png").write_bytes(path.read_bytes())
        for kind in ("Trellis2ShapeStage", "TripoSplatPreprocessImage", "RemoveBackground"):
            graph = {"1": node("LoadImage", image=path.name), "2": node(kind, image=["1", 0]),
                     "3": node("KSampler", seed=25)}
            original = auto_profile_key(graph)
            self.assertIsNotNone(original)
            graph["1"]["inputs"]["image"] = "copy.png"
            self.assertEqual(original, auto_profile_key(graph))
            graph["3"]["inputs"]["seed"] = 26
            self.assertNotEqual(original, auto_profile_key(graph))
            Image.new("RGB", (16, 16), "blue").save(self.input / "new.png")
            graph["1"]["inputs"]["image"] = "new.png"
            graph["3"]["inputs"]["seed"] = 25
            self.assertNotEqual(original, auto_profile_key(graph))

    def test_unsupported_images_fail_closed(self):
        path = self.input / "valid.png"
        frame = Image.new("RGB", (4, 4), "white")
        frame.save(path)
        frame.save(self.input / "animation.png", save_all=True, append_images=[Image.new("RGB", (4, 4))])
        (self.root / "external.png").write_bytes(path.read_bytes())
        (self.input / "link.png").symlink_to(self.root / "external.png")
        (self.input / "broken.png").write_bytes(b"invalid")
        os.mkfifo(self.input / "pipe.png")
        for name in ("missing.png", "animation.png", "../external.png", "link.png", str(path),
                     "broken.png", "pipe.png", "https://example.org/image.png", ["2", 0]):
            self.assertIsNone(auto_profile_key({"1": node("LoadImage", image=name)}), name)
        self.registry["LoadImage"] = type("OtherImage", (), {"__module__": "nodes"})
        self.assertIsNone(auto_profile_key({"1": node("LoadImage", image=path.name)}))

    @unittest.skipUnless(importlib.util.find_spec("av"), "requires the FFmpeg-backed ComfyUI decoder")
    def test_concatenated_jpegs_and_pngs_are_not_single_frame_profiles(self):
        for filename in ("upload.jpg", "upload.png"):
            path = self.input / filename
            Image.new("RGB", (8, 12), "green").save(path)
            graph = {"1": node("LoadImage", image=filename)}
            self.assertIsNotNone(auto_profile_key(graph))
            still = path.read_bytes()
            path.write_bytes(still + still)
            with Image.open(path) as image:
                self.assertEqual(getattr(image, "n_frames", 1), 1)
            self.assertIsNone(auto_profile_key(graph), filename)


if __name__ == "__main__":
    unittest.main()
