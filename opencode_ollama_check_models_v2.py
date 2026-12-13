#!/usr/bin/env python3
"""Generates an OpenCode V2 opencode.json provider block for the local Ollama fleet.

Changes vs. the original V1 script:
  - "provider"  -> "providers"     (V2 key)
  - "npm"       -> "package"       (V2 runtime package, the built-in OpenAI-compatible one)
  - "options"   -> "settings"      (V2 key for provider settings)
  - adds "settings.timeout"       and "settings.chunkTimeout"

Model-level V2 shape (OpenCode 2 validates strictly — a single V1-shaped field
such as a model-level `options` block makes OpenCode REJECT THE WHOLE PROVIDER):
  - model "options" -> "settings"  (typed provider options; `reasoningEffort` is
                                    emitted as `reasoning_effort` by the runtime)
  - model "variants" (object) -> ARRAY of {"id": ..., "settings": {...}}

Both timeout fields are part of the V2 provider Settings schema:
  - timeout:      ms for the full request, or false = no client-side request deadline
  - chunkTimeout: ms between streamed chunks; if the stream is silent that long, abort
"""

import json
import sys
import urllib.request
import urllib.error

# Map your Ollama endpoints to friendly names and provider IDs.
# Provider IDs must be safe for `provider/model` references (no spaces).
SERVERS = [
    {
        "id": "volciclab-2",
        "name": "Ollama on The Decent Workstation",
        "url": "http://192.168.42.8:11434"
    },
    {
        "id": "volciclab-spark-one",
        "name": "DGX Spark One",
        "url": "http://192.168.42.11:11434"
    },
    {
        "id": "volciclab-spark-two",
        "name": "DGX Spark Two",
        "url": "http://192.168.42.12:11434"
    },
    {
        "id": "dell-tower",
        "name": "Ollama on the Dell Tower",
        "url": "http://192.168.0.6:11434"
    },
    {
        "id": "ollama-zoltan-strix-halo-laptop",
        "name": "Ollama on the Strix Halo laptop",
        "url": "http://192.168.42.94:11434"
    },
    {
        "id": "local-to-this-machine",
        "name": "Ollama on localhost",
        "url": "http://127.0.0.1:11434"
    }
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
# Applied to every matching model, on every provider. Must use V2 shapes:
#   - model `settings` with typed provider options (`reasoningEffort` is
#     mapped to `reasoning_effort` in the chat-completions body by the
#     openai-compatible runtime) — NOT a model-level `options` block.
#   - `variants` as an ARRAY of {"id": ..., "settings": {...}} — NOT the
#     old V1 object form.
# The schema is strict: an old-style block makes OpenCode drop the provider
# entirely, so keep this table the single source for those settings.
# Remove any entry (or set the table to {}) to generate plain models.
REASONING_EFFORT = {
    "default": "medium",
    "variants": [
        ("off", "none"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "xhigh"),
    ],
}
# Model IDs to apply REASONING_EFFORT to (the qwen3.8 family, all machines).
REASONING_EFFORT_MODELS = [
    "qwen3.8:27b",
    "qwen3.8-flash-next:125b-a6b-q4_K_M",
    "Qwen3.8-27B-MTP-Coding",
    "inkling-2-mini:latest",
    "inkling-2-mini-context-1m:latest",
]

# --- Per-model context-window settings (V2 shape) ────────────────────────────
# keyed by model ID -> context size in tokens. For each match this adds TWO
# parts to the model entry:
#   - limit: {"context": N}  -> what OpenCode itself believes the window is
#     (used for compaction/sizing; the only V2 field OpenCode reads)
#   - body:  {"num_ctx": N}  -> passed through the request body to the server.
#     Ollama only forwards num_ctx on newer builds (see issue #16814); on older
#     builds it is silently ignored — use a Modelfile PARAMETER num_ctx there.
CONTEXT_LIMITS = {
    "inkling-2-mini-context-1m:latest": 1048576,
}


def model_entry(model_id):
    """Build a V2 model entry, adding reasoning-effort settings and context
    limits when configured."""
    entry = {"name": model_id}
    if model_id in REASONING_EFFORT_MODELS:
        entry["settings"] = {"reasoningEffort": REASONING_EFFORT["default"]}
        entry["variants"] = [
            {"id": vid, "settings": {"reasoningEffort": effort}}
            for vid, effort in REASONING_EFFORT["variants"]
        ]
    if model_id in CONTEXT_LIMITS:
        ctx = CONTEXT_LIMITS[model_id]
        entry["limit"] = {"context": ctx}
        entry["body"] = {"num_ctx": ctx}
    return entry


def fetch_ollama_models(base_url):
    """Fetches installed models from Ollama's /api/tags endpoint."""
    api_endpoint = f"{base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(api_endpoint)
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                data = json.loads(response.read().decode("utf-8"))
                models = {}
                for m in data.get("models", []):
                    model_id = m.get("name")
                    if model_id:
                        models[model_id] = {"name": model_id}
                return models
    except Exception as e:
        print(f"WARNING: Could not connect to {base_url} -> {e}", file=sys.stderr)
        return None


def main():
    providers = {}
    summary = []

    for server in SERVERS:
        models = fetch_ollama_models(server["url"])
        if models is None:
            summary.append(f"  - {server['name']:<32} SKIP (unreachable, {server['url']})")
            continue

        providers[server["id"]] = {
            "name": server["name"],
            "package": OPENAI_COMPATIBLE_PACKAGE,
            "settings": {
                "baseURL": f"{server['url'].rstrip('/')}/v1",
                "timeout": REQUEST_TIMEOUT,
                "chunkTimeout": CHUNK_TIMEOUT_MS,
            },
            "models": {model_id: model_entry(model_id) for model_id in models},
        }
        summary.append(f"  - {server['name']:<32} {len(models):>3} model(s)")

    opencode_config = {
        "$schema": "https://opencode.ai/config.json",
        "providers": providers,
    }

    print("\n--- DISCOVERED ---")
    print("\n".join(summary))
    print("\n--- COPY/PASTE THE JSON BELOW INTO YOUR opencode.json ---\n")
    print(json.dumps(opencode_config, indent=2))


if __name__ == "__main__":
    main()
