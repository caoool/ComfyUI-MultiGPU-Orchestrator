# ComfyUI Multi-GPU Orchestrator

## Use ALL the GPUs!

<p align="center">
  <img width="48%" alt="ComfyUI-MultiGPU-Example 1" src="https://github.com/user-attachments/assets/c8bb0720-e7d3-4014-85b4-8f46461fb582" />
  <img width="48%" alt="ComfyUI-MultiGPU-Example 2" src="https://github.com/user-attachments/assets/dad6aa42-3ce2-48a0-a2e2-c8a2b9a2d4d9" />
</p>

Run workflows across the CUDA GPUs on your system from one ComfyUI session.
Queue jobs with the usual "► Run" button, and the orchestrator sends each job
to the least-busy available GPU worker.

- One ComfyUI instance controls all GPUs.
- No workflow changes or added configuration required.
- Queue progress, history, and generated media are available from the main UI.
- Supports local and cloud-hosted systems with multiple CUDA GPUs.

## Install

Clone this repository into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/caoool/ComfyUI-MultiGPU-Orchestrator.git
```

Restart ComfyUI after installation. The extension automatically starts a worker
for each visible CUDA GPU.

## Usage

Open ComfyUI as usual, load a workflow, and click **► Run**. Queue multiple jobs
to keep multiple GPUs busy. Each job runs on one GPU; the extension does not
split a single workflow across GPUs or combine their VRAM.

Use the normal queue controls to cancel individual jobs or cancel all jobs.
Cancellation requires a ComfyUI version that supports the jobs cancellation API.
With one worker per GPU, jobs fall back to the main ComfyUI process if all
workers are unavailable. Multi-slot mode returns an unavailable-worker error
in that situation so requests cannot bypass the per-GPU admission policy.

API clients can submit workflows to the main server's standard `POST /prompt`
endpoint and retrieve worker results through `/history` or `/history/{prompt_id}`.
Completed results are synchronized into the main process's existing prompt queue,
including requests without a `client_id` or WebSocket connection. History remains
available after a worker stops or restarts; clearing or deleting history applies
to both the main process and workers.

The standard `GET /api/jobs` endpoint includes running and pending worker jobs
alongside the main process's jobs, with combined filtering, sorting, and pagination.
`GET /api/jobs/{job_id}` also retrieves worker job details. Completed jobs use the
main process's synchronized history; job queries need no frontend URL rewriting.

## Multiple independent requests on one GPU

This fork adds per-GPU worker slots to the [original Orchestrator](https://github.com/obsxrver/ComfyUI-MultiGPU-Orchestrator).
The default is one worker per visible GPU. To start two on each selected GPU, set
`COMFYUI_MGPU_WORKERS_PER_GPU=2` in the primary server's environment and restart it.
Clients continue to submit standard API prompts. Each slot has its own process, queue,
log and model cache. The first slot on GPU 0 is `0-0`, the second is `0-1`.

With multiple slots, jobs on the same GPU execute one at a time until an operator
configures a measured peak for each graph allowed to overlap. Jobs on different
GPUs can run independently. Waiting jobs remain in ComfyUI's native queues and
can be canceled. Worker management uses the slot ID (for example,
`/mgpu/workers/0-1/logs`). Native save nodes using ComfyUI's file allocator
write to `output/mgpu/<worker-id>/`. All workers retain read access to the
shared output root. Custom nodes that write their own filenames must use unique
paths when run concurrently.

Measure two representative requests completed serially and concurrently on the
same card before enabling overlap for a production graph. Record wall time to
both successful outputs and the worst-case memory requirement of one request,
including model loading and decoding. To identify a graph exported in API format:

```sh
python admission.py fingerprint workflow-api.json
```

Set `COMFYUI_MGPU_ADMISSION_CONFIG` to an operator-owned JSON file visible at
the same path inside the primary container. Replace the placeholder with the
printed SHA-256 and replace the example peak with your measured upper bound in MiB.

```json
{
  "reserve_mib": 2048,
  "profiles": {
    "<64-character graph fingerprint>": {"peak_mib": 12000}
  }
}
```

Restart the primary after changing this file. Use an empty `profiles` object to
keep exclusive execution. The fingerprint covers node types and inputs; node
display metadata and integer seed changes on the standard KSampler and
KSamplerAdvanced do not affect it. A file at the same input path can change
size or content without changing the graph. Only approve graphs with bounded
inputs and measurements covering those inputs and model versions. When two
profiled jobs share a card, the gate checks live free memory, all reserved
peaks and the configured headroom before allowing the next job to start.
Reservations cover managed workers in this server instance; a separate ComfyUI
server or external CUDA service can still allocate memory.

## Worker Settings

Open the **MultiGPU** sidebar to check worker status and configure:

- **Auto start at startup** — start GPU workers automatically when ComfyUI starts.
- **Respawn failed workers** — automatically restart workers after a failure.
- **Re-queue pending jobs on respawn** — retry jobs last known to be running or
  waiting when a worker failed.

Workers stop when the main ComfyUI server shuts down or restarts.

## Logs

In the Console, use **Logs** for the main ComfyUI process and **GPU N** for an
individual worker. Worker logs are also saved to
`ComfyUI/logs/mgpu-workers/gpu-N.log` and cleared when the orchestrator starts.
