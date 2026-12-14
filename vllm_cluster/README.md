# The vLLM "Big Guns" Cluster — Single Playbook

While these are specific information for [volciclab](https://volcic.github.io/), if you operate or plan to operate a DGX Spark cluster and want to automate most of it, this may come in handy. It is not simple, and if you are new to driving LLMs, probably this is not where you should start. You could probably use another agent to help you getting this set up, and then you have a better chance though...

-----------

> **One document, one endpoint, six models, two DGX Sparks.**
>
> This is the single playbook for the 2× DGX Spark vLLM cluster. It is written to be  **self-contained**: read this one file and you can (a) use the cluster day-to-day and (b) rebuild it **from absolute scratch** after a DGX OS reinstall — no other doc needed.
>
> The cluster serves six "big gun" models as **one OpenAI-compatible endpoint** on the head, reached from the LAN exactly the way Ollama is reached:
>
> ```
> base URL   http://192.168.42.11:8000/v1
> health     http://192.168.42.11:8000/health
> ```
>
> **Backups:** the real unit of backup is the whole `/storage/vllm-assets/` directory (models + images + `bin/` + scripts + this playbook + the systemd template). Back that directory up. This playbook is the human-readable "how it all fits together" that walks you through restoring or rebuilding it.

## Table of Contents

- [Architecture & decisions](#architecture--decisions)
- [Cluster wiring (reference)](#cluster-wiring-reference)
- [Assets](#assets)
- **From scratch: rebuilding after a DGX OS reinstall**
  - [What you'll need](#from-scratch--rebuilding-after-a-dgx-os-reinstall)
  - [Step 1. DGX OS + Docker (human / sudo)](#step-1-dgx-os--docker)
  - [Step 2. Wire the two Sparks (ConnectX + RoCE)](#step-2-wire-the-two-sparks)
  - [Step 3. SSH: head → worker](#step-3-ssh-head--worker)
  - [Step 4. Get the assets on both Sparks](#step-4-get-the-assets)
  - [Step 5. Load the container images](#step-5-load-the-container-images)
  - [Step 6. Verify the tooling](#step-6-verify-the-tooling)
  - [Step 7. Serve + verify all six models](#step-7-serve--verify-all-six-models)
  - [Step 8. systemd (manual) + client config](#step-8-systemd--client-config)
- [Day-to-day use](#day-to-day-use)
- [Per-model recipes (all six)](#per-model-recipes-all-six)
- [OpenCode / client integration](#opencode--client-integration)
- [Verification status (2026-12-09)](#verification-status-2026-12-09)
- [Troubleshooting](#troubleshooting)

---

## Architecture & decisions

| Decision | Value |
| --- | --- |
| Endpoint | `http://192.168.42.11:8000/v1` (head, fixed, LAN-reachable) |
| Concurrency | **One model at a time**, first-come-first-served alongside Ollama |
| 2-node models | head = rank 0 + API · worker = rank 1 `--headless` (TP2, native multi-node) |
| 1-node models | served on the **head** (the endpoint is fixed to the head) |
| Serving path | absolute checkpoint dir, offline (no HF resolution at serve time) |
| Served names | stable: `glm-5.3-flash`, `qwen3.8-flash-next`, `deepseek-v4-flash`, `laguna-m1`, `inkling-2-mini`, `qwen4-35b-a3b` |
| API style | standard OpenAI `/v1` tree — any OpenAI-compatible client works |
| Reasoning effort | on by default in the client config, per-model variants + off-switch |
| Boot | **manual only** — systemd is a launcher, never `enabled`/autostarted |
| Persistence | systemd template `systemd/vllm_cluster@.service` (human-installed) |
| Meat barrier | the agent never runs `sudo`; everything agent-runnable is user-scoped |

### Why "one model at a time"

Each Spark has 128 GB of *unified* memory (CPU+GPU share it). The four largest models (130–166 GB of weights) need **both** Sparks and most of that memory; even the smaller models reserve tens of GB for KV cache at 1M context. So the cluster hosts **one engine at a time**. Switching models tears the current engine down and loads the next (10–30 min for the 150 GB+ models). Ollama on `:11434` uses the same memory, so it and vLLM are first-come-first-served by design.

---

## Cluster wiring (reference)

| Value | Head (`volciclab-spark-one`) | Worker (`volciclab-spark-two`) |
| --- | --- | --- |
| Management IP | **192.168.42.11** | 192.168.42.12 |
| ConnectX iface | `enp1s0f1np1` → **192.168.43.11** | `enp1s0f1np1` → 192.168.43.12 |
| RoCE HCA | `rocep1s0f1` (ACTIVE) | `rocep1s0f1` (ACTIVE) |
| vLLM role | rank 0 + API `:8000` | rank 1 `--headless` |
| Memory | 128 GB unified | 128 GB unified |
| GPU | NVIDIA GB10 (sm_121) | NVIDIA GB10 (sm_121) |

- **Rendezvous:** `--master-addr 192.168.43.11 --master-port 29501` (identical on both nodes).
- **Head → worker SSH:** key `~/.ssh/id_ed25519_shared`; worker host key accepted into
  `~/.ssh/known_hosts`. `ssh -i ~/.ssh/id_ed25519_shared volciclab@192.168.42.12` works non-interactively.
- **NCCL / Gloo / UCX** are pinned to `enp1s0f1np1` + `rocep1s0f1` inside the model recipes
  (`bin/models/*.sh`) — you don't set these by hand.

> The two **management** IPs (`…42.11/.12`) are how the LAN (and your laptop) reaches the Sparks. The two **ConnectX** IPs (`…43.11/.12`) are the high-speed link used *between* the Sparks for tensor-parallel traffic. Don't confuse them.

---

## Assets

Everything lives under `/storage/vllm-assets/`. **The head is the source of truth** — it holds the assets *and* all tooling (`bin/`, `download-overnight.sh`, this playbook, the systemd template). The **worker is asset-only** (weights + image tars + loaded images); it is driven from the head over SSH and deliberately has no tooling.

| Asset | Size | Location | Notes |
| --- | --- | --- | --- |
| `models/GLM-5.3-Flash-FP4-Local` | 166G | both | 42 st; needs b12x image |
| `models/Qwen3.8-Flash-Next-FP4-Local` | 96G | both | 21 st; fits one Spark |
| `models/DeepSeek-V4-Flash-0731` | 156G | both | **target** (official release) |
| `models/DeepSeek-V4-Flash-DSpark` | 156G | both | fallback (preview) |
| `models/Laguna-M.1-NVFP4` | 130G | both | 28 st; needs 2 nodes |
| `models/Inkling-2-Mini` | 19G | both | 2 st; fits one Spark |
| `models/Qwen4-35B-A3B-FP8` | 57G | both | 33 st; fits one Spark |
| `images/vllm-spark.tar` | 9.5G | both | `eugr/spark-vllm-b12x:nightly-20261102` |
| `images/vllm-openai-qwen4.tar` | 26.9G | both | `vllm/vllm-openai:qwen4` |
| `images/vllm-openai-nightly.tar` | 11G | both | `vllm/vllm-openai:nightly` (**moving tag** — required for Inkling) |
| `bin/vllm-serve.sh` + `bin/models/*.sh` | — | **head only** | the launch suite |
| `download-overnight.sh` | — | **head only** | the asset downloader |
| `opencode_vllm_cluster_check_models_v2.py` | — | **head only** | client JSON generator |
| `systemd/vllm_cluster@.service` | — | **head only** | unit template |
| `AGENTS.md` | — | **head only** | living state + ground rules for agents |
| `all_things_vllm_cluster_playbook.md` | — | **head only** | **this file** |

vLLM versions in the images: b12x `0.1.dev21830` (2026-11-02); qwen4 `0.1.dev26393`; nightly `0.35.0rc1.dev499`.

**Which image serves which model**

| Model | Image |
| --- | --- |
| GLM 5.3 Flash | `eugr/spark-vllm-b12x:nightly-20261102` |
| Qwen3.8 Flash-Next | `eugr/spark-vllm-b12x:nightly-20261102` |
| DeepSeek-V4-Flash | `eugr/spark-vllm-b12x:nightly-20261102` |
| Laguna M.1 | `eugr/spark-vllm-b12x:nightly-20261102` |
| Inkling 2 Mini | `vllm/vllm-openai:nightly` (b12x cannot serve it) |
| Qwen4-35B-A3B | `vllm/vllm-openai:qwen4` (fallback `:nightly`) |

---

## From scratch: rebuilding after a DGX OS reinstall

> This is the path to follow if you reinstall DGX OS on one or both Sparks and need to get  back to "all six models serving on `:8000`". It assumes you have a backup of `/storage/vllm-assets/` (Step 4 restores from it). If you don't, Step 4 can re-download everything with `download-overnight.sh` instead.

### What you'll need

| Item | Detail |
| --- | --- |
| Two DGX Sparks | 128 GB unified each, GB10 (sm_121), **same memory size** |
| QSFP cable | to connect the two Sparks' ConnectX-7 ports |
| A third machine | your laptop, on the same LAN, for orchestration + (optionally) downloading |
| Disk | ~1.5 TB free per Spark (weights + images + headroom) |
| Hugging Face account | `HF_TOKEN` — needed for the gated `nvidia/*` and `poolside/*` repos |
| Time | asset download (hours, one-time); first model start 10–30 min |

> **Meat-barrier note:** steps marked **(human / sudo)** change system state (Docker, network config, systemd). Those are run by `volciclab` with `sudo` — the agent prepares the exact copy-paste blocks but never runs `sudo` itself. Everything else here is user-scoped and agent-runnable.

### Step 1. DGX OS + Docker

**(human / sudo)** On **both** Sparks, after the DGX OS reinstall:

1. Confirm the OS booted and you can open a terminal as `volciclab`.
2. Install/enable Docker and give your user access:

   ```bash
   sudo apt-get update
   sudo apt-get install -y docker.io          # if Docker is not already present
   sudo usermod -aG docker "$USER"            # then log out + back in
   docker version                             # sanity: both Client and Server respond
   ```

3. Confirm the large data volume is present and mounted at `/storage` with ~1.5 TB free:

   ```bash
   df -h /storage
   ```

**Success:** `docker version` shows a server, and `/storage` has room for the assets.

### Step 2. Wire the two Sparks

**(human / sudo)** Connect the two Sparks' ConnectX-7 ports with the QSFP cable, then give each the same interface a fixed IP on a dedicated `/24` (we use `192.168.43.0/24`):

- head → `enp1s0f1np1` = **192.168.43.11/24**
- worker → `enp1s0f1np1` = **192.168.43.12/24**

On DGX OS (Ubuntu-based) a `netplan` config is the durable way, e.g. on the **head**:

```yaml
# /etc/netplan/60-connectx.yaml  (worker: change the address to 192.168.43.12/24)
network:
  version: 2
  renderer: networkd
  ethernets:
    enp1s0f1np1:
      dhcp4: false
      addresses: [192.168.43.11/24]
```

```bash
sudo netplan apply
```

> If your DGX OS build names the ConnectX interface differently, use `ip -br link` to find it and substitute it in the config *and* in the launch suite (`bin/vllm-serve.sh` > `CONNECTX_IF`) and the model recipes.

Then confirm the link + RoCE on **both** Sparks:

```bash
ip -br addr show enp1s0f1np1          # shows 192.168.43.11/12
ibstat 2>/dev/null | head            # or: show_gpus — the HCA should be ACTIVE / "LinkUp"
ping -c3 192.168.43.12                # from the head → worker, and vice-versa
```

**Success:** the two Sparks ping each other across `192.168.43.x`, and the RoCE HCA (`rocep1s0f1`) reports ACTIVE on both.

### Step 3. SSH: head → worker

The head drives the worker's rank-1 container over SSH. Set up key-based, non-interactive access **from the head** (run on the head):

**(human / sudo optional)** — this is user-scoped, no sudo needed:

```bash
# on the HEAD, as volciclab
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519_shared      # if you don't already have it
ssh-copy-id -i ~/.ssh/id_ed25519_shared.pub volciclab@192.168.42.12
# accept the worker host key (or use ssh-keyscan):
ssh-keyscan 192.168.42.12 >> ~/.ssh/known_hosts

# verify non-interactive:
ssh -i ~/.ssh/id_ed25519_shared -o BatchMode=yes volciclab@192.168.42.12 'echo worker-ok && docker version --format "{{.Server.Version}}"'
```

**Success:** the last command prints `worker-ok` and a Docker server version with no password/confirmation prompt.

### Step 4. Get the assets

You have two options. **Option A (recommended) restores from your backup; Option B re-downloads from Hugging Face + Docker Hub.**

**Option A — restore a backed-up `/storage/vllm-assets/`**

If your backup is on a laptop or another box, push it to **both** Sparks:

```bash
# from the machine holding the backup (e.g. your laptop)
rsync -avP --partial /path/to/backup/vllm-assets/ volciclab@192.168.42.11:/storage/vllm-assets/
rsync -avP --partial /path/to/backup/vllm-assets/ volciclab@192.168.42.12:/storage/vllm-assets/
```

`rsync -P` is resumable — an interrupted transfer is just a re-run. Then **verify** (both Sparks should list the same things):

```bash
for h in 192.168.42.11 192.168.42.12; do
  echo "== $h =="; ssh volciclab@$h 'ls -1 /storage/vllm-assets/models /storage/vllm-assets/images'
done
```

**Option B — (re)download with `download-overnight.sh`**

This is a fault-tolerant, resumable, idempotent downloader that pulls the six HF checkpoints and the three Docker images (as validated tars) into `models/` and `images/`. It runs on the **head**. The manifest (`HF_REPOS` + `IMAGES` at the top of the script) is:

| Asset | Source | ~Size |
| --- | --- | --- |
| GLM 5.3 Flash | `nvidia/GLM-5.3-Flash-FP4-Local` | ≈166 GB |
| Qwen3.8 Flash-Next | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | ≈96 GB |
| DeepSeek-V4-Flash | `deepseek-ai/DeepSeek-V4-Flash-0731` | ≈156 GB |
| Laguna M.1 | `poolside/Laguna-M.1-NVFP4` | ≈130 GB |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | ≈19 GB |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8` | ≈57 GB |
| b12x image | `eugr/spark-vllm-b12x:nightly-20261102` | ≈9.5 GB |
| qwen4 image | `vllm/vllm-openai:qwen4` | ≈26.9 GB |
| nightly image | `vllm/vllm-openai:nightly` | ≈11 GB (moving tag) |

Prereqs on the box you run it from: `hf` CLI (with `HF_TOKEN` set for the gated repos)
and `docker` (for the image pulls). Then:

```bash
# on the HEAD, as volciclab — run from /storage so assets land in /storage/vllm-assets/
cd /storage
export HF_TOKEN=hf_xxxxxxxxx           # needed for nvidia/* and poolside/*
bash /storage/vllm-assets/download-overnight.sh          # foreground
# …or detached:  setsid bash /storage/vllm-assets/download-overnight.sh >/dev/null 2>&1 </dev/null &
# watch:         tail -f "$(ls -t /storage/vllm-assets/logs/download-*.log | head -1)"
```

The script **resumes** and **retries** each asset (a connection drop overnight just picks back up), and finishes with a `VERIFICATION` block + `ok=…  incomplete=…`. **Re-run it** until `incomplete=0`. It validates image tars (a truncated `docker save` is rejected, not accepted) before promoting them from `*.part`.

Then copy the finished `models/` + `images/` to the **worker**:

```bash
# from the head
rsync -avP --partial /storage/vllm-assets/models/  volciclab@192.168.42.12:/storage/vllm-assets/models/
rsync -avP --partial /storage/vllm-assets/images/ volciclab@192.168.42.12:/storage/vllm-assets/images/
```

**Success:** on **both** Sparks, `ls /storage/vllm-assets/models` shows all six checkpoint dirs (each with a `config.json` + weight shards) and `ls /storage/vllm-assets/images` shows the three tars.

> **Gated repos:** `nvidia/*` and `poolside/*` need a valid `HF_TOKEN`. `Qwen/*` and `thinkingmachines/*` are public. **Disk:** ~500 GB of weights **and** ~47 GB of images on each Spark.

### Step 5. Load the container images

**(agent-runnable, no sudo)** — `docker load` as the user in the docker group. Do this on **both** Sparks:

```bash
for h in 192.168.42.11 192.168.42.12; do
  echo "== $h =="
  ssh volciclab@$h 'cd /storage/vllm-assets/images && \
    for t in vllm-spark.tar vllm-openai-qwen4.tar vllm-openai-nightly.tar; do
      docker load -i "$t"
    done && docker images --format "{{.Repository}}:{{.Tag}}" | sort'
done
```

**Success:** `docker images` on both shows `eugr/spark-vllm-b12x`, `vllm/vllm-openai` (tags `qwen4` and `nightly`).

> A **truncated** image tar fails `docker load` with `unexpected EOF`. If one does, re-pull just that image on the head (`docker pull vllm/vllm-openai:qwen4`), `docker save` it to a fresh tar, and re-copy. `download-overnight.sh` already guards against this.

### Step 6. Verify the tooling

**(agent-runnable)** Confirm the head has the launch suite and every script is syntactically valid, and that the worker has the assets it needs:

```bash
# on the HEAD
cd /storage/vllm-assets
for f in bin/vllm-serve.sh bin/models/*.sh download-overnight.sh; do bash -n "$f" && echo "OK $f"; done
python3 -c "import ast; ast.parse(open('opencode_vllm_cluster_check_models_v2.py').read()); print('OK json-gen')"
bin/vllm-serve.sh list          # prints the six models, node counts, ctx class, image
```

**Success:** all `bash -n` checks pass, and `vllm-serve.sh list` shows all six models with the expected node counts (2 for GLM/DeepSeek/Laguna; 1 for Qwen3.8/Inkling/Qwen4).

### Step 7. Serve + verify all six models

**(agent-runnable)** Bring each model up and run the built-in probe (one tiny chat completion). This is exactly how the 2026-12-09 verification was done. Because it's one-model-at-a-time, do them sequentially:

```bash
cd /storage/vllm-assets/bin
for m in glm-5.3-flash deepseek-v4-flash laguna-m1 qwen3.8-flash-next inkling-2-mini qwen4-35b-a3b; do
  ./vllm-serve.sh use "$m"        # stop whatever is up, start this one, wait for healthy
  ./vllm-serve.sh probe "$m"      # one tiny chat completion; prints reasoning + answer + usage
done
```

`use` blocks until `/health` returns 200 (10–30 min for the 150 GB+ models; first start is slower — kernel/AOT warmup). After each `probe`, confirm `max_model_len` and that a tool-call request returns `finish_reason: tool_calls` (the 2026-12-09 pass exercised all of these).

**Success:** all six serve on `:8000`, each `probe` returns a real answer with parsed reasoning, and tool-calling works. The **Verification status** table below records the exact settings that passed.

### Step 8. systemd + client config

**(human / sudo for the unit copy)** Install the launcher unit **manually** (decision: never `enable`/autostart):

```bash
# head node, as volciclab
sudo cp /storage/vllm-assets/systemd/vllm_cluster@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start   vllm_cluster@glm-5.3-flash     # or any of the six names
sudo systemctl status vllm_cluster@glm-5.3-flash
sudo systemctl stop    vllm_cluster@glm-5.3-flash
```

Then generate and paste the client config (see [OpenCode / client integration](#opencode--client-integration)).

**You're back.** All six models are reachable at `http://192.168.42.11:8000/v1`.

---

## Day-to-day use

All of this is **agent-runnable** (no sudo) from the head:

```bash
cd /storage/vllm-assets/bin

./vllm-serve.sh list                        # what can be served, on how many nodes
./vllm-serve.sh use <model> [mode]          # Ollama-style switch: stop current, start new,
                                            #   wait for healthy  ← the everyday command
./vllm-serve.sh start <model> [mode]        # start (without stopping anything first)
./vllm-serve.sh status [model]              # container + :8000 + health + served model
./vllm-serve.sh logs <model> [-w] [-n N]    # follow head logs (-w adds the worker)
./vllm-serve.sh probe <model>               # one tiny chat completion
./vllm-serve.sh stop <model>                # tear down (head, and worker for 2-node models)
```

`use` is the one you'll reach for: it's how you "pick a model" the way you would with Ollama — e.g. `./vllm-serve.sh use laguna-m1`, then point your client at `http://192.168.42.11:8000/v1` with model id `laguna-m1`.

Modes (per model; see [Per-model recipes](#per-model-recipes-all-six) for the default and meaning of each):

| Model | Modes (default first) |
| --- | --- |
| `glm-5.3-flash` | `1m` · `500k` |
| `deepseek-v4-flash` | `dspark` · `none` · `mtp` |
| `laguna-m1` | `fp8kv` · `cudagraph` · `nvfp4kv` |
| `qwen3.8-flash-next` | (single config, no mode) |
| `inkling-2-mini` | `1m` · `1m-plain` · `dspark` · `none` |
| `qwen4-35b-a3b` | `full` · `lmo` · `nospec` |

---

## Per-model recipes (all six)

Full flag lists live in `bin/models/<name>.sh` (single source of truth). Each entry below: what it is, how it's launched, modes, and the live-verified caveats.

### GLM 5.3 Flash — `glm-5.3-flash` (2 nodes)

- **166 GB FP4 MoE.**
B12X attention/linear/MoE, MTP k=5, `glm45` reasoning / `glm47` tool parsers, `modelopt_mixed` quant, `b12x` load format. **1M context (default).**
- **Modes:**
`1m` (DEFAULT, verified live 2026-12-09) · `500k` (fallback).
- **Live finding:**
1M with `--decode-context-parallel-size 2` **requires** `--cp-kv-cache-interleave-size 4` — without it: `ValueError: GLM C4 DCP requires cp_kv_cache_interleave_size to be divisible by 4, got 1`. The recipe sets it.
- **Reasoning effort (verified):**
chat template honors `low` / `high` / `max` (anything else > `max`); no off-switch.
- `--gpu-memory-utilization 0.87`, 4 seqs, 4K batched tokens.

### Qwen3.8 Flash-Next — `qwen3.8-flash-next` (1 node, head)

- **96 GB FP4 MoE**
  - fits one 128 GB Spark
  - **256K hard context cap.**
  - GDN decode kernel `b12x`, MTP k=4, `qwen3` / `qwen3_xml` parsers, util 0.8.
  - Multimodal (`--limit-mm-per-prompt '{"image":1}'`). No mode.
- **Live finding:**
the official 2×64 GB recipe's `--kv-cache-memory-bytes 3G` cap is **wrong for a single 128 GB node** — 256K ctx needs 4.93 GiB KV and vLLM aborts ("…larger than the available KV cache memory (3.0 GiB)"). Removed; KV now sizes from the ~6.4 GB left by util 0.8 after the 96 GB weights.
- **Reasoning effort (verified):**
template accepts `xhigh` (default) / `medium` / `low` only — `high`/`max`/other names **400**; `none` → thinking off (intercepted by vLLM).

### DeepSeek-V4-Flash — `deepseek-v4-flash` (2 nodes)

- **284B/13B MoE, 156 GB (0731 official release).**
  - **1M context** (MLA, tiny KV).
  - DSpark k=5 probabilistic spec decode,
  - `deepseek_v4` tokenizer/tool/reasoning parsers,
  - thinking on by default.
  - **Image: b12x.**
- **Image adaptations (both verified live):**
  - `--attention-backend B12X_MLA_SPARSE` is not registered in our build → we pin `B12X` (resolves to the same sparse-MLA impl).
  - And `--load-format instanttensor` aborts in this image (InstantTensor lacks `_determine_buffer_size`) → we use default (safetensors) loading.
- **Modes:**
  - `dspark` (default)
  - `none` (no spec decode)
  - `mtp` (auto-switches to the DSpark-preview checkpoint + MTP k=2 — the 0731 checkpoint has no MTP head).
- **Reasoning effort (verified):** `off`/`low`/`high`/`max` (default `high`).
- 8 seqs, 8K batched tokens, util 0.85.

### Laguna M.1 — `laguna-m1` (2 nodes)

- **225B/23B MoE, 130 GB NVFP4.** **256K hard cap (YaRN) — the max.**
  - `poolside_v1` tool+reasoning parsers,
  - `enable_thinking` on by default (binary — no effort scale).
  **Image: b12x.** `TORCH_CUDA_ARCH_LIST=12.1a`, block 256, util 0.82.
- **Live findings (verified 2026-12-09):**
  1. **NVFP4 KV cache is impossible in our image** — every attention backend rejects `kv_cache_dtype=nvfp4`. **FP8 KV is the working setting (default mode).**
  2. `VLLM_NVFP4_GEMM_BACKEND` is a reference-runtime env var, **not honored by our build**. NVFP4 dense GEMM still routes to flashinfer cutlass JIT, which got **OOM-killed (exit 137)** compiling at `-j16` under the 130 GB weight load → fixed with `MAX_JOBS=4`.
- **Modes:**
  - `fp8kv` (default)
  - `cudagraph` (PIECEWISE)
  - `nvfp4kv` (reference setting — aborts on our image, kept for future images).
- ⚠️ Quirk: vLLM can't auto-init the reasoning token IDs (startup warning) — the `poolside_v1` parser still separates reasoning correctly, but `usage.reasoning_tokens` reads 0.

### Inkling 2 Mini — `inkling-2-mini` (1 node, head)

- **26.4B looped MoE (3.5B active), 19 GB.** Multimodal.
  - `inkling` reasoning+tool parsers, DSpark k=7 speculator bundled in the checkpoint. **1M context (default).**
- **Image (verified): `vllm/vllm-openai:nightly`.**
The b12x build **cannot serve this checkpoint** — its `model_type inkling2_loop` / arch `Inkling2LoopForConditionalGeneration` is unknown to that build; the nightly image has the arch registered.
- **Live findings (verified 2026-12-09):**
  1. **1M context WORKS** (`max_model_len: 1048576`; probe + tool-calls OK) — the 256K "Spark cap" in the official recipe is not a hard limit on a 128 GB node.
  2. **`reasoning_effort` is honored** — the chat template maps named efforts to a float via `effort_map`: `none=0.0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh/max=0.99` (unset → 0.9 == `high`). vLLM rejects `off` (400); `none` = thinking off.
- **Modes:** `1m` (DEFAULT) · `1m-plain` (no spec) · `dspark` (256K + spec) · `none` (256K).

### Qwen4-35B-A3B — `qwen4-35b-a3b` (1 node, head)

- **35B/3B MoE, ~57 GB FP8, 1M context, multimodal.** Prefix caching, TP1, **KV fp8 on GB10**, indexer KV fp8, util 0.75, `qwen4` tool+reasoning parsers, MTP k=3 spec decode.
- **Image: `vllm/vllm-openai:qwen4`** (fallback `:nightly`) — the b12x build (2026-11-02) predates Qwen4.
- **Reasoning effort (verified):** `off`/`low`/`high`/`xhigh` (default `high`).
- **Modes:** `full` (default) · `lmo` (drops the vision encoder — use if the ViT needs a newer driver) · `nospec`.
- First start: `VLLM_ENGINE_READY_TIMEOUT_S=1800`.

---

## OpenCode / client integration

`opencode_vllm_cluster_check_models_v2.py` (on the head) generates the V2 `opencode.json`
provider block. The model list is **static — all six** — so the pasted file never goes
stale when models are switched:

```bash
python3 opencode_vllm_cluster_check_models_v2.py            # emit the JSON block
python3 opencode_vllm_cluster_check_models_v2.py --check    # + GET /v1/models
python3 opencode_vllm_cluster_check_models_v2.py --probe    # + one tiny completion
python3 opencode_vllm_cluster_check_models_v2.py --no-variants   # drop reasoning-effort
```

- Provider id: `volciclab-spark-vllm` → `baseURL http://192.168.42.11:8000/v1`.
- `timeout: false` (no client-side request deadline) · `chunkTimeout: 900000` ms.
- **Reasoning-effort variants** are applied **only** to the models live-verified to honor it, with the exact names each chat template accepts (an unsupported name 400s, so the set is per-model):

  | Model | Variants (default in bold) |
  | --- | --- |
  | `glm-5.3-flash` | low / high / **max** |
  | `deepseek-v4-flash` | off / low / **high** / max |
  | `qwen4-35b-a3b` | off / low / **high** / xhigh |
  | `qwen3.8-flash-next` | off / low / medium / **xhigh** |
  | `inkling-2-mini` | off / low / medium / **high** / xhigh |
  | `laguna-m1` | — (binary `enable_thinking`, no effort scale) |

Any OpenAI-compatible client works: point it at `http://192.168.42.11:8000/v1` and use the served model id (e.g. `glm-5.3-flash`).

---

## Verification status (2026-12-09)

**All six models are verified live** on this exact hardware/software, covering every path: 2-node TP2 with B12X + spec decode (GLM, DeepSeek-V4), 2-node TP2 with flashinfer-cutlass NVFP4 (Laguna), and single-node for the three smaller models (Qwen3.8, Inkling, Qwen4). The Ollama-style `use` switch was exercised across the GLM → Qwen3.8 → Laguna → Inkling sequence.

| Model | Verified configuration |
| --- | --- |
| GLM 5.3 Flash | 2-node TP2, **1M ctx (default)** `max_model_len: 1048576`, B12X + MTP k=5, probe OK, tool-calls OK, effort `low/high/max`. Needed `--cp-kv-cache-interleave-size 4`. 500K fallback kept. |
| Qwen3.8 Flash-Next | 1-node TP1 (head), **256K (hard cap)**, GDN+b12x + MTP k=4, probe OK, tool-calls OK, effort `off/low/medium/xhigh` (`high` 400s). Removed the wrong 3G KV cap. |
| DeepSeek-V4-Flash | 2-node TP2, 0731 checkpoint, **1M ctx**, DSpark k=5, probe + tool-calls OK, effort `off/low/high/max`. `instanttensor` + `B12X_MLA_SPARSE` both adapted for our image. |
| Laguna M.1 | 2-node TP2, **256K (hard cap)**, **FP8 KV (default)**, `MAX_JOBS=4`, probe OK, tool-calls OK. `usage.reasoning_tokens` reads 0 but reasoning parses correctly. |
| Inkling 2 Mini | 1-node TP1 (head), **1M ctx (default)**, nightly image, DSpark k=7, probe OK, tool-calls OK, effort via `effort_map`. |
| Qwen4-35B-A3B | 1-node TP1 (qwen4 image), **1M ctx**, probe OK, tool-calls OK, effort `off/low/high/xhigh`. |
| Cluster link | RoCE ACTIVE both nodes · SSH head→worker OK · all images loaded both · **all six verified** · `use` switcher proven. |

---

## Troubleshooting

**Serving / runtime**

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `port 8000 is already in use` | another vLLM model or service | `vllm-serve.sh stop <model>` or free the port |
| Container dies at startup | flag/image mismatch for the model | `vllm-serve.sh logs <name>` (add `-w` for worker) — read the last error line |
| Head hangs at "waiting for engine" (2-node) | worker rank failed to join | `vllm-serve.sh logs <name> -w` — the worker log has the cause |
| `Host key verification failed` (SSH to worker) | known_hosts lost | `ssh-keyscan 192.168.42.12 >> ~/.ssh/known_hosts` |
| `image not loaded locally` | after a fresh install | `docker load -i /storage/vllm-assets/images/<tar>` |
| DSpark spec decode crashes on sm_121 | kernel unverified in this build | restart with `MODE=none` (DeepSeek/Inkling) |
| Qwen4 vision encoder errors | driver vs. ViT | `MODE=lmo` (`--language-model-only`) |
| `B12X_MLA_SPARSE` unknown backend | newer recipe name | our recipes already pin `B12X` |
| GLM: `…cp_kv_cache_interleave_size to be divisible by 4` | missing flag in 1M/DCP=2 | recipe already sets `--cp-kv-cache-interleave-size 4` |
| Qwen3.8: `KV cache … larger than … (3.0 GiB)` | a `--kv-cache-memory-bytes` cap from a 2-node recipe | recipe already has no cap (single 128 GB node) |
| Laguna: `kv_cache_dtype not supported` (all backends) | NVFP4 KV needs the reference runtime | use default `fp8kv` mode (FP8 KV) |
| Laguna: ninja `exit 137` during flashinfer JIT | `-j16` compile under 130 GB weight load | recipe sets `MAX_JOBS=4` |
| Slow first start | AOT/compile cache warmup | expected — 10–30 min for big models; later starts are faster |
| Ollama can't load a model while vLLM runs | unified-memory contention (by design) | stop the vLLM model to reclaim GPU memory |

**Assets / download**

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `401`/`403` on a repo during download | `HF_TOKEN` missing/expired, or gated repo | `export HF_TOKEN=…`; confirm with `hf auth whoami` |
| A repo stuck retrying all night | throttled window, or the repo is huge | re-run in the morning (it resumes); raise `HF_WORKERS` slightly |
| `hf` not found | CLI not installed / not on PATH | `python3 -m pip install --user "huggingface_hub[cli]"`; `export PATH="$HOME/.local/bin:$PATH"` |
| `docker: command not found` | Docker not installed | finish the Docker step; the downloader skips images and flags it |
| Pull fails `no matching manifest` | arch mismatch / bad tag | the downloader uses `--platform linux/arm64`; check the tag |
| `docker load` → `unexpected EOF` | truncated image tar | re-pull that image on the head, `docker save` to a fresh tar, re-copy (downloader guards this) |
| `rsync` to a Spark fails | key-based SSH not set up | run the SSH step; `ssh volciclab@192.168.42.11 'echo ok'` |
| Spark `/storage` full | not enough disk | free space, or trim the manifest to the models you actually use |
