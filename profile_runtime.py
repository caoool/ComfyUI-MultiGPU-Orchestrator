"""Identify the CUDA device and execution environment of a pinned ComfyUI worker."""

from __future__ import annotations

import enum
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from uuid import UUID


REVISION_ENV = "COMFYUI_MGPU_PROFILE_REVISION"

# Model search paths and unknown future execution options stay in the signature.
_IGNORED_ARGS = {
    "auto_launch", "comfy_api_base", "cuda_device", "database_url", "disable_auto_launch", "dont_print_server",
    "enable_cors_header", "front_end_root", "front_end_version", "listen", "log_stdout", "output_directory",
    "port", "previews_directory", "temp_directory", "tls_certfile", "tls_keyfile", "user_directory", "verbose",
}
_MEMORY_ENV = (
    "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING", "CUDA_MODULE_LOADING",
    "CUBLAS_WORKSPACE_CONFIG", "CUDNN_CONV_WSCAP_DBG", "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT",
)


@lru_cache(maxsize=1)
def core_source_signature() -> str | None:
    """Hash the installed execution code once per process, including local edits."""
    try:
        import comfyui_version

        root = Path(comfyui_version.__file__).resolve().parent
        if not all((root / name).is_file() for name in ("nodes.py", "execution.py", "comfy/model_management.py")):
            return None
        sources = list(root.glob("*.py"))
        for package in ("comfy", "comfy_extras", "comfy_execution", "comfy_api"):
            sources.extend((root / package).rglob("*.py"))
        digest = hashlib.sha256()
        for source in sorted(sources):
            digest.update(os.fsencode(source.relative_to(root)))
            digest.update(b"\0")
            digest.update(hashlib.sha256(source.read_bytes()).digest())
        return digest.hexdigest()
    except (ImportError, AttributeError, OSError, TypeError):
        return None


def _json_option(value):
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=lambda item: json.dumps(item, default=_json_option, sort_keys=True))
    if isinstance(value, Path):
        return str(value)
    raise TypeError("unknown ComfyUI option type")


@lru_cache(maxsize=1)
def _backend_versions():
    versions = {}
    for package in ("xformers", "triton", "sageattention", "flash-attn", "comfy-kitchen", "comfy-aimdo", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def runtime_signature(gpu_index: int) -> str | None:
    """Return a digest, or None when the worker cannot establish a usable identity.

    Device ordinals can change across launches. Read the hardware UUID from the
    worker's sole visible device. Change REVISION_ENV and restart when replacing
    opaque backend binaries, models with preserved file metadata, or node hooks.
    """
    try:
        import comfyui_version
        import torch
        from comfy.cli_args import args

        if (type(gpu_index) is not int or gpu_index < 0 or getattr(args, "cpu", False)
                or torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0):
            return None
        device = torch.cuda.get_device_properties(0)
        uuid = device.uuid
        if isinstance(uuid, bytes) and len(uuid) == 16:
            uuid = UUID(bytes=uuid)
        else:
            uuid = UUID(str(uuid).lower().removeprefix("gpu-").removeprefix("mig-"))
        core = core_source_signature()
        versions = (comfyui_version.__version__, torch.__version__, torch.version.cuda)
        if (not uuid.int or type(device.total_memory) is not int or device.total_memory <= 0
                or not core or not re.fullmatch("[0-9a-f]{64}", core)
                or not all(isinstance(version, str) and version.strip() for version in versions)):
            return None
        driver_info = Path("/proc/driver/nvidia/version")
        identity = {
            "format": 1, "uuid": uuid.hex, "bytes": device.total_memory,
            "versions": versions, "core": core, "backends": _backend_versions(),
            "os": sys.platform, "python": list(sys.version_info[:3]),
            "driver": driver_info.read_text() if driver_info.is_file() else None,
            "args": {key: value for key, value in vars(args).items() if key not in _IGNORED_ARGS},
            "env": {key: os.environ[key] for key in _MEMORY_ENV if key in os.environ},
            "revision": os.environ.get(REVISION_ENV, ""),
        }
        encoded = json.dumps(identity, allow_nan=False, sort_keys=True, default=_json_option, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()
    except Exception:
        # Torch can raise backend-specific exceptions even when CUDA is installed.
        return None
