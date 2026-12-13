#!/usr/bin/env python3
"""Generates an OpenCode V2 opencode.json provider block for an Unsloth (unsloth-studio) fleet.

Same V2 conventions as opencode_ollama_check_models_v2.py / opencode_lemonade_check_models_v2.py:
  - "provider"  -> "providers"     (V2 key)
  - "npm"       -> "package"       (V2 runtime package, the built-in OpenAI-compatible one)
  - "options"   -> "settings"      (V2 key for provider settings)
  - adds "settings.timeout"        and "settings.chunkTimeout"

Unsloth server (unsloth-studio) API, discovered from its OpenAPI spec (/openapi.json):
  - GET  {url}/v1/models                  -> {"object":"list","data":[{"id","quant","display_name","loaded",...}]}
  - POST {url}/v1/load                    -> body {"model_path": <id>} (the only required field);
                                             holds the connection until the load settles;
                                             response includes context_length / max_context_length
  - GET  {url}/v1/load-progress           -> {"phase": null|"mmap"|"ready", "bytes_loaded", "bytes_total", "fraction"}
  - POST {url}/v1/unload                  -> body {"model_path": <id>}
  - POST {url}/v1/chat/completions        -> OpenAI-compatible; REFUSES with
                                             "No model loaded. Call POST /inference/load first.
                                              Or enable Model auto-switch (Settings > API)..."
                                             until the model is loaded.
  - GET  {url}/api/models/local           -> per-model "partial" flag (true = HF download incomplete)
  - GET  {url}/api/settings/openai-auto-switch   -> {"enabled": bool, "auto_download_model": bool, ...}
  - PUT  {url}/api/settings/openai-auto-switch   -> same shape (e.g. {"enabled": true})

VERIFIED ON THIS FLEET (2026-11-22, Strix Halo laptop, 127.0.0.1:8888)
  - unsloth/Inkling-2-Mini-GGUF: load OK, server reports context=1048576 (native 1M —
    matches CONTEXT_LIMITS), but the probe chat then FAILED with
    "vk::Queue::submit: ErrorOutOfDeviceMemory" — the 1M-token KV cache does not fit
    the iGPU. Try --load-params (e.g. {"engine_kv_cache_dtype":"fp8"} halves the KV
    cache, or "max_seq_length"/"cpu_fallback"/"gpu_layers" tweaks), or run it on a
    machine with more VRAM.
  - unsloth/Qwen3.8-27B-GGUF: full chain OK (answered in ~8s, ~2.5 tok/s on the iGPU).

IMPORTANT OPERATIONAL NOTES
  1. Models are NOT auto-loaded by default. For OpenCode to use them on demand, enable
     "Model auto-switch" (Settings > API in the Unsloth UI) or run this script with
     --enable-auto-switch. This script only flips `enabled`; it does NOT touch
     `auto_download_model` (that flag makes the server fetch incomplete models from
     Hugging Face — surprising downloads).
  2. /v1/models also lists models proxied from Ollama (IDs prefixed "ollama/").
     Those are normally ALREADY covered by your Ollama provider block, so they are
     SKIPPED by default; pass --all to include them.
  3. A model with partial=true (incomplete HF download) will hang a load until it
     finishes downloading — the probe skips those by default (see --include-partial).

Model-level V2 shape (OpenCode 2 validates strictly — a single V1-shaped field
such as a model-level `options` block makes OpenCode REJECT THE WHOLE PROVIDER):
  - model "settings" carries typed provider options (`reasoningEffort` is emitted
    as `reasoning_effort` by the openai-compatible runtime) — NOT a model-level
    `options` block.
  - model "variants" is an ARRAY of {"id": ..., "settings": {...}}.
  - model "limit" is {"context": int, "input": int, "output": int} (all optional) —
    this is how we advertise a 1M context window (e.g. Inkling-2-Mini).

Timeout fields (V2 provider Settings schema):
  - timeout:      ms for the full request, or false = no client-side request deadline
  - chunkTimeout: ms between streamed chunks; if the stream is silent that long, abort
"""

import argparse
import json
import sys
import threading
import time
import urllib.request
import urllib.error

# Map your Unsloth (unsloth-studio) machines to friendly names and provider IDs.
# Provider IDs must be safe for `provider/model` references (no spaces).
SERVERS = [
    {
        "id": "zoltan-strix-halo-laptop",
        "name": "Unsloth on the Strix Halo laptop",
        "url": "http://127.0.0.1:8888",
    },
    # Add other machines as they come online, e.g.:
    # {
    #     "id": "volciclab-2",
    #     "name": "Unsloth on The Decent Workstation",
    #     "url": "http://192.168.42.8:8888",
    # },
]

# --- Timeout settings (millisecond values, or False to disable) -------------
# timeout:      False  -> no client-side deadline for the whole request.
#               Use a number (e.g. 1800000 = 30 min) for a hard cap instead.
# chunkTimeout: abort if the response stream delivers nothing for this many ms
#               (catches a dead LAN connection or a wedged server).
REQUEST_TIMEOUT = False
CHUNK_TIMEOUT_MS = 900_000

# Runtime package for any OpenAI-compatible server (built into OpenCode V2).
OPENAI_COMPATIBLE_PACKAGE = "@opencode/ai/providers/openai-compatible"

# --- Context-length overrides (model ID -> max context in tokens) -----------
# Emitted as model-level V2 `limit: {"context": N}` so OpenCode knows how much
# context to allow. Unsloth does not expose per-model context sizes until a
# model is loaded, so keep this table as the single source for them.
# (Inkling-2-Mini is a Thinking Machines model with a 1M window; confirmed via
# the Unsloth server's own model catalog: openrouter/thinkingmachines/inkling-2-mini
# -> context 1048576.)
CONTEXT_LIMITS = {
    "unsloth/Inkling-2-Mini-GGUF": 1_048_576,
}

# --- Reasoning-effort settings (V2 syntax, keyed by model ID) --------------
# Applied to every matching model discovered on this fleet. Must use V2 shapes:
#   - model `settings` with typed provider options (`reasoningEffort` is
#     mapped to `reasoning_effort` in the chat-completions body by the
#     openai-compatible runtime) — NOT a model-level `options` block.
#   - `variants` as an ARRAY of {"id": ..., "settings": {...}} — NOT the
#     old V1 object form.
# The schema is strict: an old-style block makes OpenCode drop the provider
# entirely, so keep this table the single source for those settings.
# Remove any entry (or set the list to []) to generate plain models.
# Note: if a served model ever rejects the `reasoning_effort` body field, drop
# its ID from REASONING_EFFORT_MODELS.
REASONING_EFFORT = {
    "default": "medium",
    "variants": [
        ("off", "none"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "xhigh"),
    ],
}
# Model IDs to apply REASONING_EFFORT to (Unsloth serves these as `unsloth/<name>-GGUF`).
REASONING_EFFORT_MODELS = [
    "unsloth/Inkling-2-Mini-GGUF",
    "unsloth/Qwen3.8-27B-GGUF",
]


def model_entry(model_id):
    """Build a V2 model entry, adding context limits / reasoning-effort settings when configured."""
    entry = {"name": model_id}
    if model_id in CONTEXT_LIMITS:
        entry["limit"] = {"context": CONTEXT_LIMITS[model_id]}
    if model_id in REASONING_EFFORT_MODELS:
        entry["settings"] = {"reasoningEffort": REASONING_EFFORT["default"]}
        entry["variants"] = [
            {"id": vid, "settings": {"reasoningEffort": effort}}
            for vid, effort in REASONING_EFFORT["variants"]
        ]
    return entry


def _get_json(url, timeout=10):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_unsloth_models(base_url):
    """Fetches available models from unsloth-studio's /v1/models endpoint."""
    try:
        data = _get_json(f"{base_url.rstrip('/')}/v1/models")
        return [m for m in data.get("data", []) if m.get("id")]
    except Exception as e:
        print(f"WARNING: Could not connect to {base_url} -> {e}", file=sys.stderr)
        return None


def fetch_unsloth_partial_models(base_url):
    """Returns {model_id: partial_bool} for locally-cached models ({} if unknown).

    partial=true means the GGUF download from Hugging Face is incomplete —
    loading such a model would hang until the download finishes.
    """
    try:
        data = _get_json(f"{base_url.rstrip('/')}/api/models/local")
        return {m["id"]: bool(m.get("partial")) for m in data.get("models", []) if m.get("id")}
    except Exception:
        return {}


def fetch_unsloth_auto_switch(base_url):
    """Returns the openai-auto-switch settings dict ({} if unavailable)."""
    try:
        return _get_json(f"{base_url.rstrip('/')}/api/settings/openai-auto-switch")
    except Exception:
        return {}


def set_unsloth_auto_switch(base_url, enabled):
    """PUT /api/settings/openai-auto-switch {"enabled": bool}. Returns (ok, detail)."""
    url = f"{base_url.rstrip('/')}/api/settings/openai-auto-switch"
    body = json.dumps({"enabled": enabled}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
        return True, f"enabled={data.get('enabled')}"
    except urllib.error.HTTPError as e:
        return False, _error_message_from_http_error(e)
    except Exception as e:
        return False, str(e)


def _error_message_from_http_error(e):
    """Extract unsloth-studio's human-readable error text from an HTTP error body."""
    message = f"HTTP {e.code}"
    try:
        err = json.loads(e.read().decode("utf-8"))
    except Exception:
        return message
    if isinstance(err, dict):
        blob = err.get("error", err)
        if isinstance(blob, dict):
            for key in ("message", "detail"):
                if blob.get(key):
                    return f"{message} — {blob[key]}"
        if err.get("detail"):
            return f"{message} — {err['detail']}"
    return message


def load_model(base_url, model, timeout, extra_params=None):
    """POST /v1/load in a background thread; poll /v1/load-progress until settled.

    extra_params (dict) is merged into the request body — e.g.
    {"engine_kv_cache_dtype": "fp8"} halves the KV cache memory, or
    {"max_seq_length": 131072} to cap the context the server allocates.

    Returns (ok, detail). The load POST can hold the connection for a long time
    (mmap of a big GGUF, or — for partial models — finishing a download), so we
    run it in a thread and watch load-progress from the main thread.
    """
    url = f"{base_url.rstrip('/')}/v1/load"
    body = {"model_path": model}
    if extra_params:
        body.update(extra_params)
    body = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})

    state = {}

    def do_load():
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                state["resp"] = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            state["error"] = _error_message_from_http_error(e)
        except Exception as e:
            state["error"] = str(e)

    t = threading.Thread(target=do_load, daemon=True)
    t.start()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if "resp" in state or "error" in state:
            break
        try:
            p = _get_json(f"{base_url.rstrip('/')}/v1/load-progress", timeout=5)
            if p.get("phase") == "ready":
                t.join(timeout=30)
                break
        except Exception:
            pass
        time.sleep(3)

    t.join(timeout=30)

    if "error" in state:
        return False, f"load failed: {state['error']}"
    if "resp" not in state:
        return False, f"{timeout}s cap hit — load may still be in flight on the server"
    resp = state["resp"] or {}
    detail = "loaded"
    for key in ("context_length", "max_context_length", "native_context_length"):
        if isinstance(resp.get(key), (int, float)):
            detail += f" (context={resp.get('context_length')}, " \
                      f"max={resp.get('max_context_length')}, native={resp.get('native_context_length')})"
            break
    return True, detail


def unload_model(base_url, model):
    """POST /v1/unload. Returns (ok, detail)."""
    url = f"{base_url.rstrip('/')}/v1/unload"
    body = json.dumps({"model_path": model}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        return True, data.get("status", "ok")
    except urllib.error.HTTPError as e:
        return False, _error_message_from_http_error(e)
    except Exception as e:
        return False, str(e)


def chat_once(base_url, model, timeout):
    """One tiny chat completion. Returns (ok, detail)."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 24,
        "temperature": 0.1,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return False, _error_message_from_http_error(e)
    except Exception as e:
        return False, str(e)

    elapsed = time.monotonic() - start
    detail = f"answered in {elapsed:.1f}s"
    usage = body.get("usage") or {}
    if isinstance(usage.get("completion_tokens"), (int, float)) and usage["completion_tokens"]:
        detail += f" (~{usage['completion_tokens'] / max(elapsed, 0.001):.1f} tok/s)"
    return True, detail


def run_probe(server, model, probe_timeout, keep_loaded, load_params=None):
    """load -> chat -> (unload unless --keep-loaded). Returns (status, detail)."""
    base = server["url"]

    ok, detail = load_model(base, model, probe_timeout, extra_params=load_params)
    if not ok:
        return "FAIL", detail

    ok, chat_detail = chat_once(base, model, probe_timeout)
    if not ok:
        detail += f"; chat: {chat_detail}"
        if not keep_loaded:
            unload_model(base, model)
        return "FAIL", detail

    if keep_loaded:
        return "OK", f"{detail}; {chat_detail}  [kept loaded]"

    ok, detail = unload_model(base, model)
    if not ok:
        return "OK", f"{detail}; {chat_detail}; (unload failed: {detail})"
    return "OK", f"{detail}; {chat_detail}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate an OpenCode V2 providers block for an Unsloth (unsloth-studio) fleet.")
    parser.add_argument("--all", action="store_true",
                        help="include 'ollama/*' models that unsloth proxies from Ollama "
                             "(by default they are skipped — your Ollama provider block covers them)")
    parser.add_argument("--include-partial", action="store_true",
                        help="also emit models whose GGUF download is incomplete "
                             "(the probe skips them by default — loading one hangs until "
                             "the Hugging Face download finishes)")
    parser.add_argument("--probe", action="store_true",
                        help="after printing the JSON, load each model and send one tiny "
                             "chat completion (load -> chat -> unload) to prove the chain works")
    parser.add_argument("--probe-models", default="",
                        help="comma-separated model IDs to probe (default: all emitted models)")
    parser.add_argument("--probe-timeout", type=int, default=240,
                        help="per-step client-side time cap in seconds (default: 240)")
    parser.add_argument("--keep-loaded", action="store_true",
                        help="after probing, leave the model loaded instead of unloading it")
    parser.add_argument("--load-params", default="",
                        help='extra JSON object merged into POST /v1/load, e.g. '
                             '\'{"engine_kv_cache_dtype":"fp8"}\' (halves KV cache memory) or '
                             '\'{"max_seq_length":131072}\' (cap the context the server allocates)')
    parser.add_argument("--enable-auto-switch", action="store_true",
                        help="PUT /api/settings/openai-auto-switch {enabled: true} so the server "
                             "loads models on demand for OpenCode (does NOT enable auto_download_model)")
    args = parser.parse_args()

    load_params = None
    if args.load_params:
        try:
            load_params = json.loads(args.load_params)
        except json.JSONDecodeError as e:
            parser.error(f"--load-params is not valid JSON: {e}")
        if not isinstance(load_params, dict):
            parser.error("--load-params must be a JSON object")

    providers = {}
    summary = []
    probes = []

    for server in SERVERS:
        models = fetch_unsloth_models(server["url"])
        if models is None:
            summary.append(f"  - {server['name']:<32} SKIP (unreachable, {server['url']})")
            continue

        partial = fetch_unsloth_partial_models(server["url"])

        selected = []
        for m in models:
            mid = m["id"]
            if not args.all and mid.startswith("ollama/"):
                continue
            is_partial = bool(partial.get(mid, False))
            if is_partial and not args.include_partial:
                continue
            selected.append((mid, m, is_partial))

        if not selected:
            summary.append(f"  - {server['name']:<32} SKIP (no non-ollama models discovered)")
            continue

        provider_id = f"{server['id']}-unsloth"
        probes.append({
            "label": server["name"],
            "server": server,
            "models": [mid for mid, _, _ in selected],
        })
        providers[provider_id] = {
            "name": server["name"],
            "package": OPENAI_COMPATIBLE_PACKAGE,
            "settings": {
                "baseURL": f"{server['url'].rstrip('/')}/v1",
                "timeout": REQUEST_TIMEOUT,
                "chunkTimeout": CHUNK_TIMEOUT_MS,
            },
            "models": {mid: model_entry(mid) for mid, _, _ in selected},
        }
        n_partial = sum(1 for _, _, p in selected if p)
        suffix = f"  ({n_partial} partial!)" if n_partial else ""
        skipped_ollama = sum(1 for m in models if m["id"].startswith("ollama/"))
        if skipped_ollama:
            suffix += f"  (+{skipped_ollama} ollama-proxied, use --all)"
        summary.append(f"  - {server['name']:<32} {len(selected):>3} model(s){suffix}")

    # Auto-switch is what lets OpenCode load models on demand.
    for server in SERVERS:
        auto = fetch_unsloth_auto_switch(server["url"])
        if not auto:
            continue
        if not auto.get("enabled"):
            summary.append(
                f"  - {server['name']:<32} auto-switch OFF — enable in Unsloth "
                f"(Settings > API) or rerun with --enable-auto-switch, "
                f"or OpenCode requests will fail until a model is loaded"
            )
        if args.enable_auto_switch:
            ok, detail = set_unsloth_auto_switch(server["url"], True)
            summary.append(
                f"  - {server['name']:<32} auto-switch {'enabled: ' + detail if ok else 'FAILED: ' + detail}")

    if not providers:
        print("No unsloth models found on any reachable server.\n"
              "Try --all / --include-partial, or check that the server is running and "
              "has models (Settings in the Unsloth UI).", file=sys.stderr)

    opencode_config = {
        "$schema": "https://opencode.ai/config.json",
        "providers": providers,
    }

    print("\n--- DISCOVERED ---")
    print("\n".join(summary))
    if providers:
        print("\n--- COPY/PASTE THE JSON BELOW INTO YOUR opencode.json ---\n")
        print(json.dumps(opencode_config, indent=2))

    if args.probe:
        want = [x.strip() for x in args.probe_models.split(",") if x.strip()]
        targets = []
        for probe in probes:
            for mid in probe["models"]:
                if want and mid not in want:
                    continue
                targets.append((probe["label"], probe["server"], mid))
        if not targets:
            print("\n--- PROBE ---\n  (nothing to probe: no models discovered)", file=sys.stderr)
            return
        print("\n--- PROBE (load -> one tiny completion -> unload, serial; "
              "cold loads can take a while) ---")
        for label, server, mid in targets:
            status, detail = run_probe(server, mid, args.probe_timeout, args.keep_loaded, load_params)
            print(f"  {status:<4} {label + ' : ' + mid:<64} {detail}")


if __name__ == "__main__":
    main()
