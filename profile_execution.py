"""Match native queue items to measurements and interpret ComfyUI's execution status."""

import hashlib
import json
import logging
import os
from functools import wraps
from pathlib import Path

if __package__:
    from .auto_profile_key import auto_profile_key
    from .auto_profiles import AutoProfileStore
    from .peak_measurement import PeakMeasurement
    from .profile_runtime import runtime_signature
else:
    from auto_profile_key import auto_profile_key
    from auto_profiles import AutoProfileStore
    from peak_measurement import PeakMeasurement
    from profile_runtime import runtime_signature


def make_store(gpu):
    path = os.environ.get("COMFYUI_MGPU_PROFILE_DIR")
    if path:
        signature = runtime_signature(gpu)
        if signature:
            return AutoProfileStore(Path(path), signature)
        logging.warning("[ComfyUI-MGPU] GPU runtime identity unavailable. Automatic profiles disabled.")
    return None


def item_key(item):
    """Partial requests and preview modes can execute a different GPU workload."""
    graph, extra, outputs = item[2:5]
    if not isinstance(extra, dict) or not isinstance(outputs, (tuple, list, set)) or not outputs:
        return None
    if any(type(target) is not str or target not in graph for target in outputs):
        return None
    if not (graph_key := auto_profile_key(graph)):
        return None
    dimensions = [graph_key, sorted(outputs), extra.get("preview_method")]
    return hashlib.sha256(json.dumps(dimensions, separators=(",", ":")).encode()).hexdigest()


def _status_field(status, field):
    return status.get(field) if isinstance(status, dict) else getattr(status, field, None)


def execution_outcome(status):
    """Only a successful execution with explicit empty initial cache can train."""
    messages = _status_field(status, "messages") or ()
    cold = success = failed = False
    for event, data in messages:
        if event == "execution_error":
            error = (str(data.get("exception_type", "")) + " " + str(data.get("exception_message", ""))).lower()
            if any(token in error for token in ("outofmemory", "out of memory", "cuda_error_out_of_memory",
                                                "cublas_status_alloc_failed", "cudnn_status_alloc_failed")):
                return "oom"
            failed = True
        elif event == "execution_interrupted":
            failed = True
        elif event == "execution_cached":
            cold = data.get("nodes") == []
        elif event == "execution_success":
            success = True
    completed = _status_field(status, "status_str") == "success" and _status_field(status, "completed") is True
    if cold and success and not failed and completed:
        return "cold_success"
    return "skip"


def reset_execution_cache_for_calibration(executor_type, gate):
    """Use the native executor's reset only for a newly admitted calibration job."""
    native_execute = executor_type.execute

    @wraps(native_execute)
    def execute(executor, prompt, prompt_id, *args, **kwargs):
        if gate.calibrating_id == str(prompt_id):
            try:
                executor.reset()
            except Exception:
                # Even after a reset failure, native cache events and status must
                # prove a complete uncached execution for a sample to qualify.
                logging.warning("[ComfyUI-MGPU] Could not reset execution cache for calibration", exc_info=True)
        return native_execute(executor, prompt, prompt_id, *args, **kwargs)

    executor_type.execute = execute
