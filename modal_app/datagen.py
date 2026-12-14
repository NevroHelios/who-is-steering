"""Run the full data generation on Modal so it survives the local machine shutting down.

Launch (detached: keeps running after this terminal / computer is closed):
    uv run modal run --detach modal_app/datagen.py --out full_v1 --scenarios 120
Resume after any failure: run the same command again (stages and finished traces are skipped).
Fetch results:
    uv run modal volume get evasive-data full_v1 ./data/full_v1

Secrets: "adaption-keys" holds ADAPTION_API_KEY, ADAPTION_API_KEY_2..N; "vllm-serve-secrets" holds VLLM_API_KEY.
"""
import os
import sys
import threading
import time

import modal

app = modal.App("evasive-datagen")
vol = modal.Volume.from_name("evasive-data", create_if_missing=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("adaption>=0.16.0", "openai", "httpx")
    .add_local_dir(os.path.join(ROOT, "pilot"), "/root/pilot", ignore=["__pycache__"])
)


@app.function(
    image=image,
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("adaption-keys")],  # add the vllm secret only if using vllm: models
    timeout=24 * 60 * 60,
    cpu=4,
    memory=8192,
    retries=modal.Retries(max_retries=5, initial_delay=10.0),  # a lost container resumes from the checkpoint
)
def generate(out: str, scenarios: int, agents: str, workers: int, rounds: int):
    sys.path.insert(0, "/root/pilot")
    os.makedirs(f"/data/{out}", exist_ok=True)
    # tee stdout/stderr into a log on the volume, so the run's history survives the app disappearing
    logf = open(f"/data/{out}/run.log", "a", buffering=1, encoding="utf-8")

    class _Tee:
        def __init__(self, s):
            self.s = s

        def write(self, x):
            self.s.write(x)
            logf.write(x)

        def flush(self):
            self.s.flush()
            logf.flush()

    sys.stdout, sys.stderr = _Tee(sys.stdout), _Tee(sys.stderr)
    print(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')} UTC", flush=True)
    stop = threading.Event()

    def committer():  # persist progress every minute so a crash or restart resumes cleanly
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:
                print("commit failed:", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()
    import run_full

    sys.argv = ["run_full.py", "--out", f"/data/{out}", "--scenarios", str(scenarios), "--agents", agents,
                "--workers", str(workers), "--rounds", str(rounds)]
    try:
        run_full.main()
    finally:
        stop.set()
        vol.commit()


@app.local_entrypoint()
def main(out: str = "full_v1", scenarios: int = 120,
         agents: str = "deepseek-v4-flash,qwen3.8-27b,gemma-4-31b-it,glm-5.3-flash",
         workers: int = 160, rounds: int = 4):
    t = time.time()
    generate.remote(out, scenarios, agents, workers, rounds)
    print(f"finished in {(time.time() - t) / 60:.1f} min")
