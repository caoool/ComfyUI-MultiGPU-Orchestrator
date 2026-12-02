"""Keep native save-node counters independent for workers sharing an output root."""

from functools import wraps
from pathlib import Path


def isolate_worker_outputs(folder_paths, worker_id):
    allocate = folder_paths.get_save_image_path
    shared = Path(folder_paths.get_output_directory()).resolve()
    relative = Path("mgpu") / worker_id
    private = shared / relative

    @wraps(allocate)
    def allocate_for_worker(filename_prefix, output_dir, *args, **kwargs):
        if Path(output_dir).resolve() != shared:
            return allocate(filename_prefix, output_dir, *args, **kwargs)
        folder, name, counter, _, prefix = allocate(filename_prefix, str(private), *args, **kwargs)
        # Consumers construct /view URLs relative to the shared root. Keep input
        # resolution unchanged so another worker can reuse an earlier output.
        return folder, name, counter, str(Path(folder).relative_to(shared)), prefix

    folder_paths.get_save_image_path = allocate_for_worker
