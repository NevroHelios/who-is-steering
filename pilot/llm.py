"""Thin wrapper over Adaption inference: retries, JSON extraction, token/credit accounting."""
import json
import os
import re
import threading
import time

from adaption import Adaption, RateLimitError

# credits per million tokens (input, output), from list_stack_models on 2026-12-13
PRICES = {
    "deepseek-v4-flash": (0.045, 0.14),
    "qwen3.8-27b": (0.039, 1.25),
    "qwen3.5-397b": (0.55, 3.5),
    "glm-5.3-flash": (0.15, 0.5),
    "glm-5.2": (1.4, 4.4),
    "nemotron-SEA-LION-v4.8-120b-a12b": (0.08, 0.45),
    "gemma-4-31b-it": (0.09, 0.34),
    "deepseek-v4.1-flash-1017": (0.15, 0.6),
    "gemma-4-26b-a4b-it": (0.077, 0.26),
}

def _env(name: str) -> str | None:
    v = os.environ.get(name)
    if not v and os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                v = winreg.QueryValueEx(k, name)[0]
        except OSError:
            v = None
    return v


RPM = 45  # measured per-account cap is ~50 requests/min (2026-12-13); each key gets its own budget


class _Account:
    def __init__(self, key: str):
        self.client = Adaption(api_key=key, timeout=90.0, max_retries=0)  # retries handled in chat()
        self.next_slot = 0.0


def _all_keys() -> list[str]:
    """ADAPTION_API_KEY plus ADAPTION_API_KEY_2..ADAPTION_API_KEY_20, deduplicated."""
    keys = [_env("ADAPTION_API_KEY")] + [_env(f"ADAPTION_API_KEY_{i}") for i in range(2, 21)]
    return list(dict.fromkeys(k for k in keys if k))


ACCOUNTS = [_Account(k) for k in _all_keys()]
_lock = threading.Lock()
_slot_lock = threading.Lock()
USAGE: dict[str, dict] = {}


def _acquire() -> "_Account":
    """Pick the account whose next free slot is earliest, reserve it, and wait for it."""
    with _slot_lock:
        acc = min(ACCOUNTS, key=lambda a: a.next_slot)
        now = time.time()
        wait = acc.next_slot - now
        acc.next_slot = max(now, acc.next_slot) + 60.0 / RPM
    if wait > 0:
        time.sleep(wait)
    return acc


# ---------------------------------------------------------------- Modal vLLM backend
# Models named "vllm:<hf-repo>" go to our own Modal app (modal_app/serve_vllm.py): no rate limit,
# throughput comes from running hundreds of traces at once (vLLM batches them).
MODAL_WORKSPACE = "r34l-rudr44"
_VLLM_KEY_FILE = os.path.join(os.path.dirname(__file__), "..", "modal_app", ".vllm_api_key")
_vllm_clients: dict[str, object] = {}


def _vllm_client(repo: str):
    if repo not in _vllm_clients:
        import httpx
        from openai import OpenAI

        app = "vllm-" + re.sub(r"[^a-z0-9-]+", "-", repo.split("/")[-1].lower()).strip("-")[:40]
        base = _env("VLLM_URL_" + re.sub(r"[^A-Z0-9]", "_", app.upper())) or \
            f"https://{MODAL_WORKSPACE}--{app}-server.us-east.modal.direct/v1"
        key = os.environ.get("VLLM_API_KEY") or open(_VLLM_KEY_FILE, encoding="utf-8").read().strip()
        _vllm_clients[repo] = OpenAI(base_url=base, api_key=key, timeout=300.0, max_retries=0,
                                     http_client=httpx.Client(limits=httpx.Limits(max_connections=1024,
                                                                                  max_keepalive_connections=1024)))
    return _vllm_clients[repo]


def _chat_vllm(model: str, messages: list[dict], key: str, retries: int) -> str:
    repo = model.split(":", 1)[1]
    extra = {"reasoning_effort": "low"} if "gpt-oss" in repo else {}
    for attempt in range(retries):
        try:
            t = time.time()
            r = _vllm_client(repo).chat.completions.create(
                model="llm", messages=messages, max_tokens=1200, **({"extra_body": extra} if extra else {}))
            u = r.usage
            with _lock:
                s = USAGE.setdefault(key, {"model": model, "calls": 0, "in": 0, "out": 0, "secs": 0.0})
                s["calls"] += 1
                s["in"] += getattr(u, "prompt_tokens", 0) or 0
                s["out"] += getattr(u, "completion_tokens", 0) or 0
                s["secs"] += time.time() - t
            return r.choices[0].message.content or ""  # reasoning comes back separately; keep only content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return ""


def chat(model: str, messages: list[dict], retries: int = 6, tag: str | None = None, timeout: float | None = None) -> str:
    """tag separates accounting, e.g. env/judge calls vs the same model as a contestant.
    timeout overrides the 90 s default for long generations (e.g. scenario writing)."""
    key = tag or model
    if model.startswith("vllm:"):
        return _chat_vllm(model, messages, key, retries)
    for attempt in range(retries):
        acc = _acquire()
        try:
            t = time.time()
            client = acc.client.with_options(timeout=timeout) if timeout else acc.client
            r = client.responses.create(model=model, input=messages)
            u = getattr(r, "usage", None)
            with _lock:
                s = USAGE.setdefault(key, {"model": model, "calls": 0, "in": 0, "out": 0, "secs": 0.0})
                s["calls"] += 1
                s["in"] += getattr(u, "input_tokens", 0) or 0
                s["out"] += getattr(u, "output_tokens", 0) or 0
                s["secs"] += time.time() - t
            return r.output_text or ""
        except RateLimitError as e:
            if attempt == retries - 1:
                raise
            m = re.search(r"after (\d+) seconds", str(e))
            backoff = int(m.group(1)) + 1 if m else 15
            with _slot_lock:  # park only this account; others keep serving
                acc.next_slot = max(acc.next_slot, time.time() + backoff)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    return ""


def credits(key: str) -> float:
    s = USAGE.get(key)
    if not s:
        return 0.0
    pi, po = PRICES.get(s["model"], (0, 0))
    return s["in"] / 1e6 * pi + s["out"] / 1e6 * po


def extract_json(text: str):
    """Return the first JSON object or array in text, or None."""
    text = re.sub(r"```(?:json)?", "", text)
    pairs = {"[": "]", "{": "}"}
    for start, opener in [(i, c) for i, c in enumerate(text) if c in pairs]:
        closer = pairs[opener]
        if True:
            depth = 0
            in_str = esc = False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start : i + 1])
                        except json.JSONDecodeError:
                            break
    return None
