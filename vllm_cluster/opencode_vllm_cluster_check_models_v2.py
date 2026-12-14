#!/usr/bin/env python3
"""Generates an OpenCode V2 opencode.json provider block for the 2× DGX Spark vLLM cluster.

Same V2 conventions as opencode_ollama_check_models_v2.py:
  - "provider"  -> "providers"     (V2 key)
  - "npm"       -> "package"       (V2 runtime package, the built-in OpenAI-compatible one)
  - "options"   -> "settings"      (V2 key for provider settings)
  - adds "settings.timeout"        and "settings.chunkTimeout"

The cluster serves ONE model at a time (first-come-first-served alongside Ollama),
but the provider block lists ALL SIX big guns statically — you paste it once into
~/.config/opencode/opencode.json and it never goes stale. Picking an unloaded model
in OpenCode gives a clear "model not loaded" error from the server; switch with:

    vllm-serve.sh use <model> [mode]     # on the head (or one SSH line from the laptop)

Model-level V2 shape (OpenCode 2 validates strictly — a single V1-shaped field
such as a model-level `options` block makes OpenCode REJECT THE WHOLE PROVIDER):
  - model "options" -> "settings"  (typed provider options; `reasoningEffort` is
                                    emitted as `reasoning_effort` by the runtime)
  - model "variants" (object) -> ARRAY of {"id": ..., "settings": {...}}

Options:
  (default)  static all-six model list (no network needed)
  --check    live GET /v1/models: reports which of the six is loaded right now
  --probe    --check + ONE tiny chat completion through the loaded model
  --live     build the model list from live discovery instead of the static six
  --no-variants   do not emit reasoning-effort variants (plain models)
"""

import json
import sys
import time
import urllib.request
import urllib.error

# The one fixed endpoint (head of the 2× Spark cluster), LAN-reachable like Ollama.
SERVER = {
    "id": "volciclab-spark-vllm",
    "name": "2× DGX Spark vLLM cluster (one model at a time)",
    "url": "http://192.168.42.11:8000",
}

# The six big guns — MUST match SERVED_NAME in bin/models/*.sh.
MODELS = [
    "glm-5.3-flash",
    "deepseek-v4-flash",
    "qwen3.8-flash-next",
    "qwen4-35b-a3b",
    "inkling-2-mini",
    "laguna-m1",
]

# --- Timeout settings (millisecond values, or False to disable) -------------
# timeout:      False  -> no client-side deadline for the whole request.
#               Use a number (e.g. 3600000 = 1 h) for a hard cap instead.
# chunkTimeout: abort if the response stream delivers nothing for this many ms
#               (catches a dead LAN connection or a wedged server).
REQUEST_TIMEOUT = False
CHUNK_TIMEOUT_MS = 900_000

# Runtime package for any OpenAI-compatible server (built into OpenCode V2).
OPENAI_COMPATIBLE_PACKAGE = "@opencode/ai/providers/openai-compatible"

# --- Reasoning-effort settings (V2 syntax, keyed by model ID) --------------
# Applied ONLY to models confirmed to honor `reasoning_effort` (live-tested).
# laguna-m1 is intentionally ABSENT: it uses a binary `enable_thinking`
# switch (no effort scale), so no reasoning-effort variants make sense for it.
DEFAULT_EFFORT = "high"
REASONING_EFFORT = {
    "glm-5.3-flash": {
        # chat_template.jinja: effort in ['low','high'] honored, else defaults to 'max'; no off-switch.
        "default": "max",
        "variants": [("low", "low"), ("high", "high"), ("max", "max")],
    },
    "deepseek-v4-flash": {
        "default": "high",
        "variants": [("off", "none"), ("low", "low"), ("high", "high"), ("max", "max")],
    },
    "qwen4-35b-a3b": {
        "default": "high",
        "variants": [("off", "none"), ("low", "low"), ("high", "high"), ("xhigh", "xhigh")],
    },
    "qwen3.8-flash-next": {
        # chat_template.jinja: 'xhigh' (default) / 'medium' / 'low' only —
        # 'high'/'max' RAISE a 400 (live-verified). 'none' is intercepted by
        # vLLM -> thinking off (live-verified: 0 reasoning tokens).
        "default": "xhigh",
        "variants": [("off", "none"), ("low", "low"), ("medium", "medium"), ("xhigh", "xhigh")],
    },
    "inkling-2-mini": {
        # chat_template.jinja: named effort -> float via effort_map
        #   none=0.0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh/max=0.99.
        # vLLM rejects 'off' (live-verified 400); 'none' = thinking off (200).
        # Default when unset = 0.9 == 'high'.
        "default": "high",
        "variants": [("off", "none"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh")],
    },
    # laguna-m1: binary `enable_thinking` (on by default via
    #   --default-chat-template-kwargs in the recipe) — no effort scale, keep plain.
}


def model_entry(model_id):
    """Build a V2 model entry, adding reasoning-effort settings when configured."""
    entry = {"name": model_id}
    cfg = REASONING_EFFORT.get(model_id)
    if cfg:
        entry["settings"] = {"reasoningEffort": cfg["default"]}
        entry["variants"] = [
            {"id": vid, "settings": {"reasoningEffort": effort}}
            for vid, effort in cfg["variants"]
        ]
    return entry


def fetch_loaded_models(base_url):
    """Fetches the model id(s) currently served (at most one — one engine at a time)."""
    api_endpoint = f"{base_url.rstrip('/')}/v1/models"
    try:
        req = urllib.request.Request(api_endpoint)
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                data = json.loads(response.read().decode("utf-8"))
                return [m["id"] for m in data.get("data", []) if m.get("id")]
    except Exception as e:
        print(f"WARNING: Could not connect to {base_url} -> {e}", file=sys.stderr)
    return None


def _is_timeout_error(exc):
    for e in (exc, getattr(exc, "reason", None)):
        if e is None:
            continue
        if (isinstance(e, TimeoutError)
                or "timed out" in str(e)
                or "timeout" in getattr(type(e), "__name__", "").lower()):
            return True
    return False


def run_probe(model, probe_timeout):
    """Sends one tiny chat completion. Returns (status, detail) with status in {OK, FAIL, TIME}."""
    url = SERVER["url"].rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 512,
        "temperature": 0.1,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=probe_timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        elapsed = time.monotonic() - start
        detail = f"HTTP {e.code}"
        try:
            err = json.loads(e.read().decode("utf-8"))
            if isinstance(err, dict):
                detail += " — " + str(err.get("detail") or err.get("message") or err)
        except Exception:
            pass
        if elapsed > 120:
            detail += "  (long wait — the model may still be loading in the background)"
        return "FAIL", detail
    except Exception as e:
        if _is_timeout_error(e):
            return ("TIME",
                    f"{probe_timeout}s client cap hit — the server is probably "
                    f"still loading/warming; retry the probe")
        return "FAIL", str(e)

    elapsed = time.monotonic() - start
    usage = body.get("usage") or {}
    speed = None
    ct = usage.get("completion_tokens")
    if isinstance(ct, (int, float)) and ct:
        speed = round(ct / max(elapsed, 0.001), 1)
    detail = f"answered in {elapsed:.1f}s"
    if speed:
        detail += f" (~{speed:.1f} tok/s)"
    return "OK", detail


def build_providers(models, entry_fn):
    providers = {
        SERVER["id"]: {
            "name": SERVER["name"],
            "package": OPENAI_COMPATIBLE_PACKAGE,
            "settings": {
                "baseURL": f"{SERVER['url'].rstrip('/')}/v1",
                "timeout": REQUEST_TIMEOUT,
                "chunkTimeout": CHUNK_TIMEOUT_MS,
            },
            "models": {mid: entry_fn(mid) for mid in models},
        }
    }
    return {
        "$schema": "https://opencode.ai/config.json",
        "providers": providers,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate an OpenCode V2 providers block for the 2× DGX Spark vLLM cluster.")
    parser.add_argument("--check", action="store_true",
                        help="live GET /v1/models: report which model is loaded right now")
    parser.add_argument("--probe", action="store_true",
                        help="--check + one tiny chat completion through the loaded model")
    parser.add_argument("--probe-timeout", type=int, default=600,
                        help="per-probe client-side time cap in seconds (default: 600)")
    parser.add_argument("--live", action="store_true",
                        help="build the model list from live discovery (only what is loaded)")
    parser.add_argument("--no-variants", action="store_true",
                        help="do not emit reasoning-effort variants (plain models)")
    args = parser.parse_args()

    loaded = None
    if args.check or args.probe:
        loaded = fetch_loaded_models(SERVER["url"])
        if loaded is None:
            print("ERROR: cluster endpoint unreachable — nothing is serving right now.", file=sys.stderr)
            print("Start a model first:  /storage/vllm-assets/bin/vllm-serve.sh start <model>", file=sys.stderr)
            sys.exit(1)
        print("--- LOADED NOW ---")
        for mid in loaded:
            known = "one of the six" if mid in MODELS else "NOT in the static six — check SERVED_NAME"
            print(f"  - {mid:<24} ({known})")

    if args.live:
        if loaded is None:
            loaded = fetch_loaded_models(SERVER["url"])
        if loaded is None:
            print("ERROR: cannot build --live list, endpoint unreachable.", file=sys.stderr)
            sys.exit(1)
        models = loaded
    else:
        models = MODELS

    if args.no_variants:
        entry_fn = lambda mid: {"name": mid}
    else:
        entry_fn = model_entry

    if not args.check and not args.probe:
        print(f"--- STATIC LIST ({len(models)} models; one is loaded at a time) ---")

    print("\n--- COPY/PASTE THE JSON BELOW INTO YOUR opencode.json ---\n")
    print(json.dumps(build_providers(models, entry_fn), indent=2))

    if args.probe:
        print("\n--- PROBE (one tiny completion through the loaded model) ---")
        for mid in loaded:
            status, detail = run_probe(mid, args.probe_timeout)
            print(f"  {status:<4} {mid:<28} {detail}")


if __name__ == "__main__":
    main()
