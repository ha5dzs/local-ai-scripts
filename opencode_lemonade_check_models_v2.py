#!/usr/bin/env python3
"""Generates an OpenCode V2 opencode.json provider block for a lemonade-server fleet.

Same V2 conventions as opencode_ollama_check_models_v2.py:
  - "provider"  -> "providers"     (V2 key)
  - "npm"       -> "package"       (V2 runtime package, the built-in OpenAI-compatible one)
  - "options"   -> "settings"      (V2 key for provider settings)
  - adds "settings.timeout"        and "settings.chunkTimeout"

Lemonade twist: each (machine, recipe) pair becomes its OWN provider, so within
one provider you keep a single back-end and only switch models:

    halo-llamacpp    "Strix Halo: llamacpp"
    halo-flm         "Strix Halo: flm"
    halo-loom        "Strix Halo: loom"

Naming:
  - Provider ID:   {server-short}-{recipe}
  - Model key:     exact API model ID (unchanged — Lemonade requires it)
  - Model name:    {recipe}:{model-base}[-{quant}][:{context}]
                   e.g. "llamacpp:Inkling-2-Mini-UD-Q4_K_XL:1M"
  - Context limit: emitted as model-level "limit": {"context": N} when the
                   API reports max_context_window.

How it works:
  - GET {url}/api/v1/models -> {"data": [{ "id", "recipe", "labels", ... }, ...]}
  - models are grouped by their "recipe" (the back-end lemonade uses to load them)
  - non-chat models (no "chat" label) are skipped by default; pass --all to list
    every installed model under every back-end.
  - --probe fires ONE tiny chat completion through each chat-capable provider
    AFTER the JSON is printed (it proves "loads and answers" — not output
    quality — but catches broken back-ends with the server's own error text).
    Cold NPU/GPU loads can take a while, so each probe has a client-side cap:
    --probe-timeout (default 240 s). A timed-out probe is only a client-side
    deadline; the server keeps loading in the background.
    Probes run serially so two back-ends aren't hammering the same machine
    simultaneously.

Timeout fields (V2 provider Settings schema):
  - timeout:      ms for the full request, or false = no client-side request deadline
  - chunkTimeout: ms between streamed chunks; if the stream is silent that long, abort

Model-level V2 shape (OpenCode 2 validates strictly — a single V1-shaped field
such as a model-level `options` block makes OpenCode REJECT THE WHOLE PROVIDER):
  - model "options" -> "settings"  (typed provider options; `reasoningEffort` is
                                    emitted as `reasoning_effort` by the runtime)
  - model "variants" (object) -> ARRAY of {"id": ..., "settings": {...}}
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import urllib.error

# Map your lemonade-server machines to friendly names and provider IDs.
# Provider IDs must be safe for `provider/model` references (no spaces).
# "short" is the compact machine identifier used in provider IDs: {short}-{recipe}.
SERVERS = [
    {
        "id": "zoltan-strix-halo-laptop",
        "short": "halo",
        "name": "Strix Halo",
        "url": "http://192.168.42.94:13305",
    },
    {
        "id": "localhost",
        "short": "local",
        "name": "Localhost",
        "url": "http://127.0.0.1:13305",
    },
    # Add the lab computers here as they come online, e.g.:
    {
        "id": "volciclab-2",
        "short": "lab2",
        "name": "VolcicLab-2 (the decent workstation)",
        "url": "http://192.168.42.8:13305",
    },
    # {
    #     "id": "volciclab-spark-one",
    #     "short": "spark1",
    #     "name": "DGX Spark One",
    #     "url": "http://192.168.42.11:13305",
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
REASONING_EFFORT = {
    "default": "medium",
    "variants": [
        ("off", "none"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "xhigh"),
    ],
}
# Model IDs to apply REASONING_EFFORT to (the qwen3.8 family).
REASONING_EFFORT_MODELS = [
    # Ollama fleet
    "qwen3.8:27b",
    "qwen3.8-flash-next:125b-a6b-q4_K_M",
    "Qwen3.8-27B-MTP-Coding",
    # Lemonade fleet
    "qwen3.8-mtp-27b-FLM",
    "Qwen4-35B-A3B-GGUF",
    "Qwen4-35B-A3B-UD-Q8_K_XL-Loom",
]

# --- Naming helpers ----------------------------------------------------------

# Quant patterns to extract from model IDs or checkpoint paths
# (e.g. UD-Q4_K_XL, Q4_K_M, Q8_0, BF16).
QUANT_RE = re.compile(r'(?:UD-)?Q\d+(?:_[A-Z]+)+')

# Known recipe suffixes appended to model IDs by the Lemonade registry.
# Strip these from the model ID to get the base model name.
RECIPE_SUFFIXES = {"GGUF", "FLM", "Loom", "HRX", "hrx", "Hrx"}


def _strip_recipe_suffix(name):
    """Remove a known recipe suffix (e.g. '-GGUF', '-FLM') from a model name."""
    for suffix in RECIPE_SUFFIXES:
        if name.endswith(f"-{suffix}"):
            return name[: -len(suffix) - 1]
    return name


def _extract_quant(model):
    """Extract a quant tag (e.g. UD-Q4_K_XL) from the model ID or checkpoint."""
    for source in (model.get("id", ""), model.get("checkpoint", "")):
        if not source:
            continue
        m = QUANT_RE.search(source)
        if m:
            return m.group(0)
    return None


def _humanize_context(n):
    """1048576 -> '1M', 131072 -> '131K'."""
    if n >= 1_000_000:
        return f"{n // 1_000_000}M"
    elif n >= 1_000:
        return f"{n // 1_000}K"
    return str(n)


def model_display_name(model):
    """Build the display name: {recipe}:{base-model}[-{quant}][:{context}]."""
    recipe = model.get("recipe", "unknown")
    model_id = model.get("id", "")
    ctx = model.get("max_context_window")

    quant = _extract_quant(model)

    # Base name: strip recipe suffix; append quant if it came from the
    # checkpoint (not already embedded in the model ID).
    base = _strip_recipe_suffix(model_id)
    if quant and quant not in model_id:
        base = f"{base}-{quant}"
    base = re.sub(r"-{2,}", "-", base).strip("-")

    parts = [recipe, base]
    if ctx:
        parts.append(_humanize_context(ctx))
    return ":".join(parts)


def model_entry(model):
    """Build a V2 model entry with display name, context limit, and reasoning-effort."""
    model_id = model["id"]
    entry = {"name": model_display_name(model)}

    # Context limit from the API (new in recent Lemonade versions).
    ctx = model.get("max_context_window")
    if ctx:
        entry["limit"] = {"context": ctx}

    # Reasoning-effort settings when configured.
    if model_id in REASONING_EFFORT_MODELS:
        entry["settings"] = {"reasoningEffort": REASONING_EFFORT["default"]}
        entry["variants"] = [
            {"id": vid, "settings": {"reasoningEffort": effort}}
            for vid, effort in REASONING_EFFORT["variants"]
        ]
    return entry


# --- API helpers -------------------------------------------------------------

def fetch_lemonade_models(base_url):
    """Fetches installed models from lemonade's /api/v1/models endpoint."""
    api_endpoint = f"{base_url.rstrip('/')}/api/v1/models"
    try:
        req = urllib.request.Request(api_endpoint)
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                data = json.loads(response.read().decode("utf-8"))
                return [
                    m for m in data.get("data", [])
                    if m.get("id") and m.get("recipe")
                ]
    except Exception as e:
        print(f"WARNING: Could not connect to {base_url} -> {e}", file=sys.stderr)
    return None


# --- Probe helpers ------------------------------------------------------------

def _is_timeout_error(exc):
    for e in (exc, getattr(exc, "reason", None)):
        if e is None:
            continue
        if (isinstance(e, TimeoutError)
                or "timed out" in str(e)
                or "timeout" in getattr(type(e), "__name__", "").lower()):
            return True
    return False


def _error_message_from_http_error(e):
    """Extract lemonade's human-readable error text from an HTTP error body."""
    message = f"HTTP {e.code}"
    try:
        err = json.loads(e.read().decode("utf-8"))
    except Exception:
        return message
    blob = err.get("error", err) if isinstance(err, dict) else None
    if isinstance(blob, dict):
        for key in ("message", "error", "detail"):
            if blob.get(key):
                return f"{message} — {blob[key]}"
    return message


def run_probe(probe, probe_timeout):
    """Sends one tiny chat completion through a provider.

    Returns (status, detail) with status in {"OK", "FAIL", "TIME"}.
    'TIME' does NOT stop the server-side load — it is only a client-side cap,
    so the model may still be loadable afterwards.
    """
    url = probe["baseURL"].rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": probe["model"],
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 24,
        "temperature": 0.1,
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=probe_timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        elapsed = time.monotonic() - start
        detail = _error_message_from_http_error(e)
        if elapsed > 120:
            detail += "  (long wait — the model may still be loading in the background)"
        return "FAIL", detail
    except Exception as e:
        if _is_timeout_error(e):
            return ("TIME",
                    f"{probe_timeout}s client cap hit — the server is probably "
                    f"still loading; it may well work on the next attempt")
        return "FAIL", str(e)

    elapsed = time.monotonic() - start
    speed = None
    usage = body.get("usage") or {}
    if isinstance(usage.get("decoding_speed_tps"), (int, float)):
        speed = usage["decoding_speed_tps"]
    elif isinstance(usage.get("completion_tokens"), (int, float)) and usage["completion_tokens"]:
        speed = round(usage["completion_tokens"] / max(elapsed, 0.001), 1)
    detail = f"answered in {elapsed:.1f}s"
    if speed:
        detail += f" (~{speed:.1f} tok/s)"
    return "OK", detail


# --- Main ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate an OpenCode V2 providers block for a lemonade-server fleet.")
    parser.add_argument("--all", action="store_true",
                        help="include non-chat backends (image / STT / TTS); "
                             "by default only chat-capable models are listed")
    parser.add_argument("--probe", action="store_true",
                        help="after printing the JSON, send one tiny chat completion "
                             "through each chat-capable provider to see which "
                             "back-ends are actually alive (cold loads can take a while)")
    parser.add_argument("--probe-timeout", type=int, default=240,
                        help="per-probe client-side time cap in seconds (default: 240)")
    args = parser.parse_args()

    providers = {}
    summary = []
    probes = []

    for server in SERVERS:
        models = fetch_lemonade_models(server["url"])
        if models is None:
            summary.append(f"  - {server['name']:<24} SKIP (unreachable, {server['url']})")
            continue

        # Group models by recipe = back-end.
        by_recipe = {}
        for m in models:
            by_recipe.setdefault(m["recipe"], []).append(m)

        for recipe, recipe_models in by_recipe.items():
            chat_models = [m for m in recipe_models if "chat" in (m.get("labels") or [])]

            # Default: only chat models (recipes with at least one chat model).
            # With --all: every model under every recipe.
            if args.all:
                selected = recipe_models
            else:
                selected = chat_models
                if not selected:
                    continue  # skip non-chat recipes entirely
            if not selected:
                continue

            provider_id = f"{server['short']}-{recipe}"
            provider_name = f"{server['name']}: {recipe}"
            probes.append({
                "label": provider_name,
                "baseURL": f"{server['url'].rstrip('/')}/v1",
                "model": selected[0]["id"],
                "chat": bool(chat_models),
            })
            providers[provider_id] = {
                "name": provider_name,
                "package": OPENAI_COMPATIBLE_PACKAGE,
                "settings": {
                    "baseURL": f"{server['url'].rstrip('/')}/v1",
                    "timeout": REQUEST_TIMEOUT,
                    "chunkTimeout": CHUNK_TIMEOUT_MS,
                },
                "models": {m["id"]: model_entry(m) for m in selected},
            }
            summary.append(
                f"  - {provider_name:<30} {len(selected):>3} model(s)"
            )

    if not providers:
        print("No chat-capable lemonade models found on any reachable server.\n"
              "Try --all to list every installed model, or check that the machines "
              "are reachable / have models downloaded.", file=sys.stderr)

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
        probe_targets = [p for p in probes if p["chat"]]
        if not probe_targets:
            print("\n--- PROBE ---\n  (nothing to probe: no chat-capable providers discovered)",
                  file=sys.stderr)
            return
        print("\n--- PROBE (one tiny completion per provider, serial; "
              "cold loads can take a while) ---")
        for probe in probe_targets:
            status, detail = run_probe(probe, args.probe_timeout)
            print(f"  {status:<4} {probe['label']:<50} {detail}")


if __name__ == "__main__":
    main()
