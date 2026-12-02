import logging
import os

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"


def _register_orchestrator():
    if os.environ.get("COMFYUI_MGPU_DISABLED") == "1":
        logging.info("[ComfyUI-MGPU] Disabled by COMFYUI_MGPU_DISABLED=1")
        return

    if os.environ.get("COMFYUI_MGPU_WORKER") == "1":
        from .orchestrator import configure_worker_temp_inputs, start_parent_watchdog

        watchdog_started = start_parent_watchdog()
        configure_worker_temp_inputs()
        if os.environ.get("COMFYUI_MGPU_ADMISSION_DIR"):
            import folder_paths
            from server import PromptServer
            from .admission import install_worker_admission
            from .worker_output import isolate_worker_outputs

            try:
                isolate_worker_outputs(folder_paths, os.environ["COMFYUI_MGPU_WORKER_ID"])
                install_worker_admission(PromptServer.instance)
            except Exception as exc:
                # ComfyUI otherwise skips failed custom nodes and continues serving.
                logging.exception("[ComfyUI-MGPU] Failed to install worker admission")
                raise SystemExit(1) from exc
        logging.info(
            "[ComfyUI-MGPU] Worker mode active; orchestration disabled%s",
            " and primary-process watchdog started" if watchdog_started else "",
        )
        return

    try:
        from .orchestrator import register_routes

        register_routes()
    except Exception:
        logging.exception("[ComfyUI-MGPU] Failed to register orchestrator")


_register_orchestrator()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
