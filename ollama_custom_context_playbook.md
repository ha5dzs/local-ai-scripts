# Ollama custom context-window playbook

> Purpose: how to actually make a local Ollama model run at a non-default
> context window (e.g. 1M), as used for `inkling-2-mini-context-1m:latest`.
> This is **not** just an OpenCode config edit — Ollama allocates its KV
> cache independently of what OpenCode believes the window is.
>
> Verified on the Strix Halo laptop (0.40.18), 2026-11-25.

## Why this is needed

- OpenCode sends model config (including `body: {"num_ctx": N}`) to Ollama's
  **OpenAI-compatible** endpoint `/v1/chat/completions`.
- That layer **silently ignores `num_ctx`**. The fix exists as
  [ollama/ollama#16825](https://github.com/ollama/ollama/pull/16825) (fixes
  [#16814](https://github.com/ollama/ollama/issues/16814)) but **is not merged**
  as of this writing.
- The native `/api/chat` endpoint *does* honor `options.num_ctx` — but
  OpenCode uses `/v1`, so that path is out of reach from OpenCode.
- The reliable way to make Ollama allocate a bigger window is the
  **Modelfile** (`PARAMETER num_ctx`), which Ollama honours on every endpoint.

## Check the current state

```sh
# Live loaded instance (the ONLY thing that actually allocated a window):
ollama ps
# or: curl -s http://127.0.0.1:11434/api/ps

# What the Modelfile actually carries (no parameters => default window):
ollama show <model>
# or: curl -s -X POST http://127.0.0.1:11434/api/show \
#       -H 'Content-Type: application/json' -d '{"model":"<model>"}'
```

Look for `context_length` in `ps`/`api/ps`. That is what is ACTUAL. The GGUF
metadata's `details.context_length` (e.g. 1048576) is the *native* window and
says nothing about what Ollama allocated.

## Step 1 — Create a Modelfile

Any editor. The file inherits everything (TEMPLATE, RENDERER, PARSER,
LICENSE) from the parent via `FROM`. Only set what's different:

```sh
# e.g. inkling-2-1m-Modelfile
FROM inkling-2-mini:latest
PARAMETER num_ctx 1048576
```

Rules of thumb:
- Keep the parent model untouched — it stays as a fallback.
- Intermediate values (e.g. `524288`) work the same way if 1M is too heavy.
- `num_ctx` is in **tokens**, not MiB.

## Step 2 — Build the derived model

```sh
ollama create inkling-2-mini-context-1m -f inkling-2-1m-Modelfile
```

Verify the parameter actually made it in:

```sh
ollama show inkling-2-mini-context-1m
# -> the parameters line should show num_ctx 1.048576e+06 (or 1048576)
```

## Step 3 — Load and test, watching memory

```sh
ollama run inkling-2-mini-context-1m "hi"
```

In parallel, watch memory:

```sh
ollama ps
```

Expect a steep jump vs. the base model. Context 1M for a ~26B model means
~1M-token KV cache on top of the ~21 GB weights — this **OOM is the normal
failure mode**, not the script misbehaving. (Same failure as the Unsloth
iGPU fp16-KV case: `vk::Queue::submit: ErrorOutOfDeviceMemory`.)

If it OOMs or becomes unusable, do **not** force it:
- drop to an intermediate value (e.g. `num_ctx 524288`) and rebuild, or
- keep the base model at 262144 and move the config limit accordingly.

If it loads and generates, 1M is real.

## Step 4 — Point OpenCode at it

The config's `limit` is what OpenCode uses for its own sizing/compaction —
make it match the model's actual window:

```jsonc
"inkling-2-mini-context-1m:latest": {
  "name": "inkling-2-mini-context-1m:latest",
  // ... variants as before ...
  "limit": { "context": 1048576 },
  // Optional/inert: redundant with the Modelfile on /v1 (num_ctx is dropped).
  // Keep only if you want forward-compat with ollama PR #16825, or for clarity.
  "body": { "num_ctx": 1048576 }
}
```

The `body.num_ctx` block is **decoration** on `/v1` — it is silently dropped.
The Modelfile is what does the real work. `limit` stays in the config even
when `body` is ignored: it drives OpenCode's own compaction threshold.

For the default-context base model, set `limit` to its actual window (262144
here) so OpenCode doesn't promise 1M while the server runs at 256k.

## Step 5 — Update the generator script

If you regenerate `opencode.json` with the Ollama script, the right Modelfile
is what gives Ollama the real window — but the config side needs the same
touch. In `opencode_ollama_check_models_v2.py`:

- `REASONING_EFFORT_MODELS`: include the new derived model ID so its
  reasoning-effort variants are written.
- `CONTEXT_LIMITS`: map the new model ID → its window (e.g. `1048576`).
  This is where `limit` (and the inert `body`) come from automatically.

(Note: the base `inkling-2-mini:latest` has no Modelfile `PARAMETER num_ctx`,
so it runs at Ollama's default — 262144 here. Its config `limit` should say
262144, not the native GGUF window.)

## Gotchas

- **A loaded instance keeps its window.** `ollama ps` showing 262144 is
  authoritative for the instance that is actually resident. Changing the
  Modelfile does not resize a live load — the model must unload/reload
  (or Ollama must be restarted) for it to take effect.
- **Native GGUF window ≠ allocated window.** `ollama show` / `/api/tags`
  can report `context_length: 1048576` while the server loads at 262144 —
  only `ollama ps` / `/api/ps` tells the truth.
- **Do not enable `auto_download_model`** (or anything that pulls models
  in the background) on the Unsloth server when adding 1M-class context —
  same trap, different door.
- **`body: {"num_ctx": ...}` is a no-op on `/v1`.** If someone "fixes" the
  config by only editing `limit`, nothing changes on the server side.
- **Memory is the binding constraint.** 1M fp16 KV for a 26B model can exceed
  what's comfortable on an iGPU or a small unified-memory machine. Watch
  `ollama ps` (`size_vram`, `context_length`) while the model loads and
  while it generates.
- The derived model ID becomes available in `ollama ls` immediately; the old
  model is untouched and stays as fallback. Remove the derived one with
  `ollama rm inkling-2-mini-context-1m` when done.
- If a *future* Ollama build merges #16825, `body.num_ctx` starts working and
  the Modelfile becomes optional (but not harmful). The `limit` in the config
  is still required — OpenCode reads only that, never Ollama's reported window.

## Quick reference (commands)

```sh
cat inkling-2-1m-Modelfile
ollama create inkling-2-mini-context-1m -f inkling-2-1m-Modelfile
ollama show inkling-2-mini-context-1m
ollama run inkling-2-mini-context-1m "hi"   # watch memory
ollama ps
ollama rm inkling-2-mini-context-1m         # teardown
```

## Context-window full → compaction

Not a separate user-facing session — OpenCode compacts *within* the session:

- **Auto compaction is on by default.** When the conversation reaches the
  model's window minus the buffer, OpenCode writes a summary of the
  conversation (objective, decisions, completed/active work, files, blockers,
  next moves) and keeps the most recent ~15k tokens (configurable via
  `compaction.keep`) alongside it.
- Default threshold: `compaction.buffer` is `"15%"` (at least 16k) — for a
  1M window that means compaction runs at ~850k tokens. Raise the buffer
  (e.g. `20%`) to compact earlier if you want more headroom.
- Background compaction (default) writes the summary ahead of time while the
  session keeps going, then swaps it in when compaction is due.
- Manual compaction is always available:
  `opencode api post /api/session/<id>/compact --data '{}'` — and it works
  even when `compaction.auto` is off.
- The summary is lossy and uses the session's model by default (override
  with `agents.compaction.model`).
- If a request is rejected as too long, OpenCode compacts and retries once;
  a second rejection surfaces as an error.
- Compaction cannot help when the context is mostly fixed instructions and
  tools (e.g. 120k system + tools + 8k conversation in a 128k window).
