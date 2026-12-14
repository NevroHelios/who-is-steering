"""Throughput-tuned vLLM OpenAI-compatible server on Modal (one app per model).

Deploy (from the repo root, PowerShell):
    $env:VLLM_MODEL = "openai/gpt-oss-20b"      # optional, this is the default
    uv run modal deploy modal_app/serve_vllm.py

Git Bash:
    VLLM_MODEL=Qwen/Qwen3.8-27B uv run modal deploy modal_app/serve_vllm.py

The app name is derived from the model (e.g. "vllm-gpt-oss-20b"), so several
models can be deployed side by side. Endpoint:
    https://<workspace>--<app-name>-server.us-east.modal.direct/v1/chat/completions
    e.g. https://r34l-rudr44--vllm-gpt-oss-20b-server.us-east.modal.direct
(`modal deploy` prints the exact URL.) First request after idle cold-starts
(~3 min with cached weights); poll GET /health until 200 before sending load. Auth: `Authorization: Bearer $VLLM_API_KEY`
(key lives in Modal secret "vllm-serve-secrets" and locally in
modal_app/.vllm_api_key). Model name in requests: the HF repo id, or "llm".
Prometheus metrics: GET <url>/metrics (unauthenticated, read-only).

Stop when done:  uv run modal app stop <app-name>
"""

import json
import os
import re

import modal

# ---------------------------------------------------------------- config ---
MODEL = os.environ.get("VLLM_MODEL", "openai/gpt-oss-20b")
MODEL_REVISION = os.environ.get("VLLM_MODEL_REVISION", "")  # "" = main
GPU = os.environ.get("VLLM_GPU", "H100")  # e.g. "H100", "H100:2", "H200"
MAX_MODEL_LEN = int(os.environ.get("VLLM_MAX_MODEL_LEN", "24576"))
MAX_NUM_SEQS = int(os.environ.get("VLLM_MAX_NUM_SEQS", "512"))
MAX_BATCHED_TOKENS = int(os.environ.get("VLLM_MAX_BATCHED_TOKENS", "16384"))
GPU_MEM_UTIL = os.environ.get("VLLM_GPU_MEM_UTIL", "0.92")
MAX_CONTAINERS = int(os.environ.get("VLLM_MAX_CONTAINERS", "1"))
# How many in-flight HTTP requests Modal routes to one container. Set well
# above MAX_NUM_SEQS' useful range so vLLM (not Modal) does the queueing and
# batches everything continuously.
TARGET_CONCURRENCY = int(os.environ.get("VLLM_TARGET_CONCURRENCY", "384"))
MAX_CONCURRENCY = int(os.environ.get("VLLM_MAX_CONCURRENCY", "1024"))
EXTRA_ARGS = os.environ.get("VLLM_EXTRA_ARGS", "")  # appended verbatim (split on spaces)

N_GPU = int(GPU.split(":")[1]) if ":" in GPU else 1
APP_NAME = os.environ.get(
    "VLLM_APP_NAME",
    "vllm-" + re.sub(r"[^a-z0-9-]+", "-", MODEL.split("/")[-1].lower()).strip("-")[:40],
)

# Per-family parsers (reasoning + tool calls). Override with VLLM_EXTRA_ARGS.
def model_specific_args(model: str) -> list[str]:
    m = model.lower()
    if "gpt-oss" in m:
        return ["--enable-auto-tool-choice", "--tool-call-parser", "openai",
                "--reasoning-parser", "openai_gptoss"]
    if "qwen3" in m:
        return ["--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                "--reasoning-parser", "qwen3"]
    return []


VLLM_VERSION = "0.35.0"
VLLM_PORT = 8000
MINUTES = 60

vllm_image = (
    modal.Image.from_registry(f"vllm/vllm-openai:v{VLLM_VERSION}")
    .entrypoint([])
    # Modal detects the Python version via `python`; the vLLM image only ships `python3`.
    .run_commands("ln -sf $(which python3) /usr/bin/python")
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "VLLM_LOG_STATS_INTERVAL": "10",
    })
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(APP_NAME)

# Values the container needs to reconstruct the same config on import.
_CONTAINER_ENV = {
    "VLLM_MODEL": MODEL,
    "VLLM_MODEL_REVISION": MODEL_REVISION,
    "VLLM_GPU": GPU,
    "VLLM_MAX_MODEL_LEN": str(MAX_MODEL_LEN),
    "VLLM_MAX_NUM_SEQS": str(MAX_NUM_SEQS),
    "VLLM_MAX_BATCHED_TOKENS": str(MAX_BATCHED_TOKENS),
    "VLLM_GPU_MEM_UTIL": GPU_MEM_UTIL,
    "VLLM_MAX_CONTAINERS": str(MAX_CONTAINERS),
    "VLLM_TARGET_CONCURRENCY": str(TARGET_CONCURRENCY),
    "VLLM_MAX_CONCURRENCY": str(MAX_CONCURRENCY),
    "VLLM_EXTRA_ARGS": EXTRA_ARGS,
    "VLLM_APP_NAME": APP_NAME,
}


@app.server(
    image=vllm_image,
    gpu=GPU,
    env=_CONTAINER_ENV,
    secrets=[modal.Secret.from_name("vllm-serve-secrets")],  # VLLM_API_KEY, HF_TOKEN
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    port=VLLM_PORT,
    startup_timeout=20 * MINUTES,  # first boot downloads weights + compiles
    scaledown_window=4 * MINUTES,  # cost safety: idle containers die fast
    min_containers=0,
    max_containers=MAX_CONTAINERS,
    target_concurrency=TARGET_CONCURRENCY,
    max_concurrency=MAX_CONCURRENCY,
    unauthenticated=True,  # vLLM enforces the bearer key itself on /v1/*
)
class Server:
    @modal.enter()
    def start(self):
        import subprocess

        cmd = [
            "vllm", "serve", MODEL,
            "--served-model-name", MODEL, "llm",
            "--host", "0.0.0.0", "--port", str(VLLM_PORT),
            "--tensor-parallel-size", str(N_GPU),
            # --- throughput ---
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--max-num-seqs", str(MAX_NUM_SEQS),
            "--max-num-batched-tokens", str(MAX_BATCHED_TOKENS),
            "--gpu-memory-utilization", GPU_MEM_UTIL,
            "--max-model-len", str(MAX_MODEL_LEN),
            "--async-scheduling",
            "--uvicorn-log-level", "warning",
        ]
        if MODEL_REVISION:
            cmd += ["--revision", MODEL_REVISION]
        cmd += model_specific_args(MODEL)
        if EXTRA_ARGS.strip():
            cmd += EXTRA_ARGS.split()
        # VLLM_API_KEY env (from the secret) makes vLLM require the bearer key on /v1.
        print("launching:", " ".join(cmd), flush=True)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        self.process.terminate()


@app.local_entrypoint()
def info():
    """`modal run modal_app/serve_vllm.py` -> print the resolved config."""
    print(json.dumps({"app": APP_NAME, **_CONTAINER_ENV}, indent=2))
