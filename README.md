# Zoltan's local AI scripts

This is not a textbook implementation, it is not designed to be efficient or clever, this project is here for mere convenience.

I am currently (December 2026) a big fan of [opencode](https://opencode.ai/). As the local AI scene is continuously changing and ever-expanding, it became difficult to keep up with it: new backends and new models are released literally by the day, and this put me to a dilemma:

1. I have my _production stuff_ the trusty tools that I use as my daily driver
2. I also have my _experimental stuff_, which COULD become _production stuff_, if I like using them.

I want to try new things, but I don't want to break the existing workflow that is verified to work well. I only have so much time, and I cannot keep expensive equipment for sandbox-type playing: they must co-exist, so the travel from _experimental_ to _production_ can be as smooth as possible.

So, for opencode, these scripts create the pulp of `~.config/opencode/opencode.json`, which I can copy-paste into my own file, so I can use the production and experimental stuff _simultaneously_. Unfortunately the updates became so frequent that I begin to lose track of where I keep the latest versions, and what were the changes. But luckily, we have a version-control system to take care of this exact problem. This is what you are reading here.

These are a bunch of python scripts, and the structure and process is loosely:

* For each server:
  * There is a list of IP addresses and ports for where they run on the LANs. Not all of them will be accessible at once.

```json
      {
        "id": "zoltan-strix-halo-laptop",
        "name": "Unsloth on the Strix Halo laptop",
        "url": "http://127.0.0.1:8888",
    }
```

* For each server, and if supported, for each backend or 'recipe':
  * The model list is **queried** using the OpenAI-compatible API
    * And model-specifics (custom switches for reasoning, context where applicable) are added

```python
RECIPE_INFO = {
    "flm":         ("FastFlowLM", "flm"),
    "llamacpp":    ("Llama.CPP GPU", "llamacpp"),
    "ryzenai-llm": ("Ryzen AI LLM", "ryzenai-llm"),
    "sd-cpp":      ("SD.cpp (image generation)", "sdcpp"),
    "whispercpp":  ("Whisper.cpp (transcription)", "whispercpp"),
    "kokoro":      ("Kokoro (TTS)", "kokoro"),
}

REASONING_EFFORT_MODELS = [
    "qwen3.8:27b",
    "qwen3.8-flash-next:125b-a6b-q4_K_M",
    "Qwen3.8-27B-MTP-Coding",
    "inkling-2-mini:latest",
    "inkling-2-mini-context-1m:latest",
]
```

* These files are kept separate for each server (ollama, lemonade, unsloth, vllm, etc.), so that:
  * They can be used in isolation
  * They can be used in focused applications
  * They could be distributed as needed without having the entire repo cloned

There are some additional scripts and documentation included for when one needs to customise the installation. The file name should be self-explanatory so I could configure an installation with no/minimal attention span.

## Adapting to your fleet

Every script is self-contained: a small configuration block near the top, and generic logic below it (query the server's model list, emit one provider per machine in the current OpenCode V2 shape). For your own fleet, the config block is what you touch:

| Constant (top of each script) | What it does |
|---|---|
| `SERVERS` | One entry per machine: `id` (goes into `provider/model` references, so no spaces), `name` (display), `url`. The lemonade one also has a `short` key, which is what lands in provider IDs. A machine that cannot be reached is simply skipped with a `SKIP (unreachable, …)` line, so it is safe to list your whole fleet and run from whichever LAN you happen to be on. |
| `REASONING_EFFORT_MODELS` | Model IDs that get a reasoning-effort ladder. An empty list gives you plain model entries. |
| `REASONING_EFFORT` | The ladder itself: a `default` effort plus named `variants`. |
| `CONTEXT_LIMITS` (Ollama and Unsloth scripts) | Model ID → context size in tokens, for backends that do not advertise the window in their model list. |
| `REQUEST_TIMEOUT` / `CHUNK_TIMEOUT_MS` | Client-side deadlines (`False` = no deadline). |

Everything else is in the argument parsers: the lemonade and unsloth scripts take flags — run them with `--help` (`--all`, `--probe`, `--probe-timeout`, and for the unsloth one also `--include-partial`, `--load-params`, `--enable-auto-switch` and friends).

To add a new backend (Basalt, Halogen, Strata, and all the others out there): ask your AI agent to write a new script following the same shape — query the model list, emit the provider block.

I also use vllm [but in a cluster](vllm_cluster/README.md) and is a whole different kettle of fish from just plainly running local LLMs. Loading a 100+ GB model on its own is no simple matter, but I tried to stick to the same layout as in here. Despite this, the cluster needs manual interaction, including logging to to the cluster head over SSH. It's not going to be as convenient as merely selecting it in opencode with `/model` or with `/connect`

## Some specifics

* Make sure your servers bind to `0.0.0.0`, as opposed to `localhost` or `127.0.0.1` if you want to access them from another machine. If your machine has multiple network interfaces, you can also bind it to one specific interface or subnet.
  * Note that this is not for user control, but convenience.
    * In an office or small institution, you should probably use something more elaborate.
    * This for putting a box on the network, and access it from your favourite computer.
* You may want to set up these servers as system services. By default, these are user-specific, and they will only start once you log in.
* Ollama is controllable via environmental variables, and to a lesser extent, via its GUI.
* `lemonade-server`'s config file is in `~/.config/lemonade/config.json` (see `host` and `port`)

## Other intricacies

Things that bite when wiring local servers into OpenCode, independent of the exact models or machines involved. The scripts already bake in the safe defaults; this is the background for reading their output.

* **OpenCode 2 validates provider blocks strictly.**
Provider and model entries are `additionalProperties: false`. A single old-style (V1) model block — e.g. a model-level `options`, or `variants` as an object — can make OpenCode drop the **entire provider**. The scripts emit the current shape; if you hand-edit generated output, keep it that way. (The legacy top-level `provider` / `npm` / `options` shape still loads, but it is marked deprecated — don't build on it.)
* **The config key and the wire key are different things.**
`reasoningEffort` (camelCase, in the model's `settings`) is what OpenCode reads from the config; the runtime emits `reasoning_effort` (snake_case) in the chat-completions body. If a served model rejects the field, drop its ID from `REASONING_EFFORT_MODELS` rather than renaming the key.
* **A declared context window is a promise, not a measurement.**
Telling OpenCode a model has N tokens means the server must *allocate* a KV cache for N tokens. A 1M-window model will OOM a small GPU with the default KV-cache dtype — pick a smaller dtype (e.g. fp8) to make it fit. `limit: {"context": N}` tells OpenCode how much to *plan for*; it does not reserve memory.
* **Older Ollama builds silently ignore `num_ctx`** on the OpenAI-compatible `/v1` endpoint.
The reliable way to pin a model's window is `PARAMETER num_ctx` in a Modelfile — see `ollama_custom_context_playbook.md`.
* **Unsloth (unsloth-studio) does not auto-load models.**
Chat completions are refused with "No model loaded..." until the model is loaded (UI or API) or openai-auto-switch is enabled. Leave `auto_download_model` **off** — it silently completes partial Hugging Face downloads, and a `partial` model hangs a load until that download finishes.
* **`/v1/models` is not "what's local".**
Unsloth also lists models it proxies from local Ollama. The script skips those by default (the Ollama script already covers them) — don't "fix" that without checking for duplicates in your final config.
* **Ollama updates on Linux can obliterate the systemd unit file.**
Keep a copy of your `ollama.service` unit in the repo, so it is one copy away after an update.
