"""Identify locally executed workloads eligible for measured GPU admission."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from functools import lru_cache
from pathlib import Path


# Model changes at the same logical name invalidate the observation. Resolve
# the actual file through the worker's configured ComfyUI model directories.
_MODELS = {
    "CheckpointLoaderSimple": {"ckpt_name": "checkpoints"},
    "ImageOnlyCheckpointLoader": {"ckpt_name": "checkpoints"},
    "UNETLoader": {"unet_name": "diffusion_models"},
    "VAELoader": {"vae_name": "vae"},
    "CLIPLoader": {"clip_name": "text_encoders"},
    "DualCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders"},
    "CLIPVisionLoader": {"clip_name": "clip_vision"},
    "LoraLoader": {"lora_name": "loras"},
    "LoraLoaderModelOnly": {"lora_name": "loras"},
    "ControlNetLoader": {"control_net_name": "controlnet"},
    "UpscaleModelLoader": {"model_name": "upscale_models"},
    "LoadBackgroundRemovalModel": {"bg_removal_name": "background_removal"},
    "LoadMoGeModel": {"model_name": "geometry_estimation"},
}

# These stock paths operate on fixed tensor dimensions. Hunyuan's vanilla
# volume decoder evaluates the full configured grid in fixed-size chunks.
# Its stock VoxelToMesh extracts the content-dependent mesh on the CPU.
_SHAPE_NODES = set("""
    LoadImage PreviewImage SaveImage KSampler KSamplerAdvanced SamplerCustom
    SamplerCustomAdvanced RandomNoise KSamplerSelect BasicScheduler BasicGuider CFGGuider
    EmptyImage EmptyLatentImage EmptySD3LatentImage EmptyFlux2LatentImage
    CLIPTextEncode CLIPTextEncodeSDXL CLIPSetLastLayer CLIPVisionEncode
    ConditioningCombine ConditioningConcat ConditioningZeroOut
    FluxGuidance VAEDecode VAEEncode VAEDecodeTiled VAEEncodeTiled
    ImageScale ImageScaleBy ImageCrop ImageCropV2 ResizeAndPadImage
    ImageBatch RepeatImageBatch ImageFromBatch ImageUpscaleWithModel
    LatentUpscale LatentUpscaleBy RepeatLatentBatch LatentFromBatch
    ControlNetApply ControlNetApplyAdvanced ModelSamplingSD3 ModelSamplingAuraFlow ModelSamplingFlux
    PrimitiveInt PrimitiveBoolean EmptyLatentHunyuan3Dv2 Hunyuan3Dv2Conditioning
    Hunyuan3Dv2ConditioningMultiView VAEDecodeHunyuan3D VoxelToMesh VoxelToMeshBasic SaveGLB
""".split()) | _MODELS.keys()

# Cropping to a foreground, sparse latents, and mesh/splat rendering can all
# change allocation sizes at identical image dimensions. Match the complete
# uploaded bytes and the actual seeds for these graphs.
_CONTENT_NODES = set("""
    RemoveBackground InvertMask JoinImageWithAlpha MaskPreview ImageCropToMask
    Trellis2ShapeStage Trellis2UpsampleStage Trellis2Conditioning Trellis2TextureStage
    EmptyTrellis2LatentStructure VaeDecodeTextureTrellis VaeDecodeStructureTrellis2
    VaeDecodeShapeTrellis Pixal3DConditioning Pixal3DMultiViewConditioning
    MoGeInference MoGeGeometryToFOV ComfySwitchNode CFGOverride RescaleCFG
    GetMeshInfo RenderUVAtlas ApplyTextureToMesh BakeTextureFromVoxel MeshSmoothNormals
    PaintMesh BakeAmbientOcclusion BakeNormalMapFromMesh RemeshMesh DecimateMesh
    UnwrapMesh MeshToFile3D Preview3DAdvanced Save3DAdvanced SaveImageAdvanced
    CreateCameraInfo SplatToMesh SaveVideo RenderSplat CreateVideo SplatToFile3D
    TripoSplatConditioning TripoSplatPreprocessImage VAEDecodeTripoSplat
    TripoSplatSamplingPreview
""".split())

_SEEDS = {"KSampler": "seed", "KSamplerAdvanced": "noise_seed"}
_MAX_IMAGE_BYTES = 64 * 1024 * 1024
_MAX_IMAGE_PIXELS = 64 * 1024 * 1024
_IMAGE_SUFFIXES = {"PNG": {".png"}, "JPEG": {".jpg", ".jpeg"}, "WEBP": {".webp"}}


def _file_identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _image_identity(name, exact):
    import folder_paths

    relative, base = folder_paths.annotated_filepath(name)
    if (not relative or Path(relative).is_absolute() or ".." in Path(relative).parts
            or any(char in relative for char in "%*?[]")):
        raise ValueError("expected an image in a ComfyUI directory")
    path = Path(folder_paths.get_annotated_filepath(name)).resolve(strict=True)
    path.relative_to(Path(base or folder_paths.get_input_directory()).resolve(strict=True))
    before = _file_identity(path.stat())
    if before[2] > _MAX_IMAGE_BYTES:
        raise ValueError("image exceeds profiling limit")
    identity = _inspect_image(path, before, exact)
    if before != _file_identity(path.stat()):
        raise ValueError("image changed during profiling")
    return identity


def _video_frame_identity(stream, image_format, size):
    # Current LoadImage decodes with FFmpeg first. Pillow can report a single
    # frame for concatenated stills. Limit probing to the matching image
    # demuxer on our open file descriptor, without secondary I/O protocols.
    try:
        import av
    except ImportError:
        return None  # Older Pillow-only ComfyUI installations.
    stream.seek(0)
    demuxer = {"PNG": "png_pipe", "JPEG": "jpeg_pipe", "WEBP": "webp_pipe"}[image_format]
    options = {"protocol_whitelist": "pipe", "max_pixels": str(_MAX_IMAGE_PIXELS)}
    with av.open(stream, mode="r", format=demuxer, options=options) as container:
        video, = container.streams.video
        if (video.width, video.height) != size:
            raise ValueError("image decoders disagree on dimensions")
        packets = (packet for packet in container.demux(video) if packet.size)
        first = next(packets, None)
        if first is None or next(packets, None) is not None:
            raise ValueError("expected a single image packet")
        frames = first.decode()
        if len(frames) != 1 or (frames[0].width, frames[0].height) != size:
            raise ValueError("expected a single image frame")
        frame = frames[0]
        return (frame.format.name, getattr(frame, "rotation", 0))


@lru_cache(maxsize=128)
def _inspect_image(path, expected, exact):
    from PIL import Image

    # Cache only against server-side stat identity. Rechecking a waiting
    # ticket does not require decoding or hashing the same upload again.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        if expected != _file_identity(os.fstat(fd)):
            raise ValueError("image changed before opening")
        with Image.open(stream, formats=("PNG", "JPEG", "WEBP")) as im:
            if im.width * im.height > _MAX_IMAGE_PIXELS or getattr(im, "n_frames", 1) != 1:
                raise ValueError("expected a bounded still image")
            if path.suffix.lower() not in _IMAGE_SUFFIXES[im.format]:
                raise ValueError("image type and suffix do not match")
            shape = [im.format, im.mode, im.width, im.height, im.getexif().get(274, 1),
                     "transparency" in im.info]
            size, image_format = im.size, im.format
        shape.append(_video_frame_identity(stream, image_format, size))
        if exact:
            stream.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            shape.append(digest.hexdigest())
        if expected != _file_identity(os.fstat(fd)):
            raise ValueError("image changed while open")
    return shape


def _model_identity(category, name):
    import folder_paths

    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("expected a literal model name")
    path = Path(folder_paths.get_full_path_or_raise(category, name)).resolve(strict=True)
    return (name, str(path), _file_identity(path.stat()))


def auto_profile_key(graph: dict) -> str | None:
    """Return a worker-derived key, or None for an unsupported workload.

    Only the installed registry and server-side files establish eligibility.
    The queue gate treats an absent key as an exclusive job.
    """
    try:
        import nodes

        if not isinstance(graph, dict) or not graph:
            return None
        kinds = {node["class_type"] for node in graph.values()}
        if not kinds <= _SHAPE_NODES | _CONTENT_NODES:
            return None
        for kind in kinds:
            cls = nodes.NODE_CLASS_MAPPINGS[kind]
            native_extra = getattr(cls, "RELATIVE_PYTHON_MODULE", "").startswith("comfy_extras.")
            if cls.__module__ != "nodes" and not native_extra:
                return None
            if kind == "LoadImage" and cls is not nodes.LoadImage:
                return None
        exact = bool(kinds & _CONTENT_NODES)
        normalized = {}
        for node_id, node in graph.items():
            kind = node["class_type"]
            if not isinstance(node["inputs"], dict):
                return None
            inputs = node["inputs"].copy()
            if any(value not in ("default", "cpu") for key, value in inputs.items() if "device" in key):
                return None
            if kind.startswith("CLIPTextEncode") and any(
                isinstance(value, str) and "embedding:" in value.lower() for value in inputs.values()
            ):
                # A textual inversion embedding would be an additional model file.
                return None
            if kind == "LoadImage":
                inputs["image"] = _image_identity(inputs["image"], exact)
            for field, category in _MODELS.get(kind, {}).items():
                inputs[field] = _model_identity(category, inputs[field])
            seed = _SEEDS.get(kind)
            if not exact and seed and type(inputs.get(seed)) is int:
                inputs[seed] = 0
            # Native IsChangedCache adds is_changed to the original queue item
            # during execution. Revalidate against the worker's files at both
            # ends of the measurement, independent of this derived cache field.
            normalized[node_id] = {key: val for key, val in node.items() if key not in ("_meta", "is_changed")}
            normalized[node_id]["inputs"] = inputs
        encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()
    except Exception:
        # Missing loaders, unreadable files and malformed/unsupported graphs
        # are still executable through ComfyUI's ordinary exclusive path.
        return None
