#!/usr/bin/env bash
#
# download-overnight.sh — fault-tolerant, resumable, unattended asset downloader
# for the vLLM "big guns" (2× DGX Spark cluster).
#
# Guarantees:
#   * Resumable    — HF downloads resume partial files; complete files are skipped.
#   * Retrying     — each asset gets N attempts with backoff; a drop overnight just
#                    resumes where it stopped.
#   * Non-aborting — one asset failing never kills the rest; a re-run retries only
#                    what is still missing.
#   * Logged       — every step is timestamped to logs/.
#   * Idempotent   — safe to run many times.
#
# Run it:
#   bash download-overnight.sh                                              # foreground
#   setsid bash download-overnight.sh >/dev/null 2>&1 </dev/null &         # detach
#   tail -f "$(ls -t logs/download-*.log | head -1)"                       # watch
#
set -uo pipefail        # deliberately NOT `set -e`: we handle errors per-asset.

# --------------------------------------------------------------------------- #
# CONFIG — edit here                                                           #
# --------------------------------------------------------------------------- #
BASE_DIR="vllm-assets"
MODELS_DIR="$BASE_DIR/models"
IMAGES_DIR="$BASE_DIR/images"
LOG_DIR="$BASE_DIR/logs"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-8}"      # per-asset retry budget
BACKOFF_SECS="${BACKOFF_SECS:-90}"     # pause between attempts
HF_WORKERS="${HF_WORKERS:-4}"          # parallel files per repo
HF_TIMEOUT="${HF_TIMEOUT:-120}"        # per-request timeout (s); avoids hung sockets

# Docker images (arm64) to keep as assets. Format: "<image:tag>|<tar-name under images/>".
#   * eugr/spark-vllm-b12x — GB10-optimized b12x build; serves GLM / Qwen3.8 /
#     DeepSeek-V4 / Laguna / (probably) Inkling. Pinned tag (== :latest as of
#     2026-12-01). NOTE: predates Qwen4 (released 2026-12-03) — do NOT use it for Qwen4.
#   * vllm/vllm-openai:qwen4  — purpose-built for Qwen4; supports DGX Spark (KV fp8).
#   * vllm/vllm-openai:nightly — MOVING TARGET: fallback if :qwen4 misbehaves on GB10,
#     and it has NVFP4 KV-cache support on SM121. Refresh = delete its tar, re-run.
# To pin the b12x entry by digest (most reproducible), set VLLM_TAG to a sha256:
#   VLLM_TAG="sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215"
VLLM_IMAGE="${VLLM_IMAGE:-eugr/spark-vllm-b12x}"
VLLM_TAG="${VLLM_TAG:-nightly-20261102}"   # == :latest as of 2026-12-01
IMAGES=(
  "$VLLM_IMAGE:$VLLM_TAG|vllm-spark.tar"
  "vllm/vllm-openai:qwen4|vllm-openai-qwen4.tar"
  "vllm/vllm-openai:nightly|vllm-openai-nightly.tar"
)

# Model manifest — the "big guns". Add/remove freely.
#   Inkling: official checkpoint (ships the DSpark draft + verified Spark recipes).
#   To use the NVFP4 you already run, swap that one line for:
#     "Ennity/Inkling-2-Mini-Spark-NVFP4"
#
#   DeepSeek-V4: we now target the official 0731 release (the current/best
#   checkpoint — stronger agentic, DSpark draft module attached). It supersedes
#   the DSpark *preview* we already hold (deepseek-ai/DeepSeek-V4-Flash-DSpark,
#   which is on the Sparks but is the older preview weights). Downloads land in
#   models/DeepSeek-V4-Flash-0731/ alongside the preview dir — no collision.
#   Restore the preview line if you ever want to re-pull it:
#     "deepseek-ai/DeepSeek-V4-Flash-DSpark"
#
#   Qwen4-35B-A3B: released 2026-12-03. 35B / 3B-active MoE, 1M context,
#   multimodal, ~56 GB FP8 weights (the "NVFP4" in the model's name is the
#   KV-cache dtype at serve time, NOT the weight format). PUBLIC repo — no
#   HF_TOKEN needed. Fits ONE Spark (TP1). Needs a newer vLLM than our b12x
#   image → serve with vllm/vllm-openai:qwen4 (or :nightly), both pulled below.
HF_REPOS=(
  "nvidia/GLM-5.3-Flash-FP4-Local"
  "nvidia/Qwen3.8-Flash-Next-FP4-Local"
  "deepseek-ai/DeepSeek-V4-Flash-0731"
  "poolside/Laguna-M.1-NVFP4"
  "thinkingmachines/Inkling-2-Mini"
  "Qwen/Qwen4-35B-A3B-FP8"
)

# --------------------------------------------------------------------------- #
# Setup                                                                        #
# --------------------------------------------------------------------------- #
mkdir -p "$MODELS_DIR" "$IMAGES_DIR" "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="$LOG_DIR/download-$STAMP.log"
: >"$LOG_FILE"

log()     { local m="[$(date '+%F %T')] $*"; printf '%s\n' "$m"; printf '%s\n' "$m" >>"$LOG_FILE"; }
on_exit() { local s=$?; if (( s != 0 )); then log "!! unexpected exit (status $s) — re-run to resume"; fi; }
trap on_exit EXIT

if [[ -z "${HF_TOKEN:-}" ]]; then
  log "WARN: HF_TOKEN not set — gated repos (nvidia/*, poolside/*) may be rejected."
fi
command -v hf >/dev/null 2>&1 || { log "FATAL: 'hf' not found — run the prerequisites step first."; exit 1; }
if python3 -c 'import hf_transfer' 2>/dev/null; then HF_XFER=1; else HF_XFER=0; fi   # fast path, optional

log "==== START $(date) ===="
log "BASE_DIR=$BASE_DIR"
log "IMAGES: ${IMAGES[*]}"
log "HF_TOKEN=$([[ -n "${HF_TOKEN:-}" ]] && echo set || echo MISSING)   hf_transfer=$HF_XFER"
log "----------------------------------------"

# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
# 0 if the local dir looks complete (config.json + at least one weight file).
is_repo_done() {
  local dir="$1" f
  [[ -f "$dir/config.json" ]] || return 1
  for f in "$dir"/*.safetensors* "$dir"/*.gguf "$dir"/*.bin; do
    [[ -e "$f" ]] && return 0
  done
  return 1
}

# DESC CMD... — run a resumable command (hf download / docker pull), retrying.
run_retry() {
  local desc="$1"; shift
  local i
  for ((i=1; i<=MAX_ATTEMPTS; i++)); do
    log "▶ $desc   (attempt $i/$MAX_ATTEMPTS)"
    if "$@" 2>&1 | tee -a "$LOG_FILE"; then
      log "✓ $desc"
      return 0
    fi
    log "✗ $desc — attempt $i failed; sleeping ${BACKOFF_SECS}s then resuming"
    sleep "$BACKOFF_SECS"
  done
  log "✗✗ $desc — still failing after $MAX_ATTEMPTS (will retry on next run)"
  return 1
}

# 0 if the tar is a COMPLETE, loadable image archive: a readable tar whose
# manifest.json lists a Config + Layers all present as blobs. A truncated /
# partial `docker save` (blobs only, no metadata) FAILS this check even though
# it is non-empty — which a mere `[[ -s ]]` would wrongly accept.
is_tar_ok() {
  local tar="$1"
  [[ -s "$tar" ]] || return 1
  python3 - "$tar" <<'PY'
import tarfile, json, sys
try:
    tf = tarfile.open(sys.argv[1])
    names = set(tf.getnames())
    f = tf.extractfile("manifest.json")
    man = json.loads(f.read()) if f is not None else None
    e = (man[0] if isinstance(man, list) else man) or {}
    cfg, layers = e.get("Config"), e.get("Layers") or []
    sys.exit(0 if (cfg and cfg in names and layers and all(L in names for L in layers)) else 1)
except Exception:
    sys.exit(1)
PY
}

# --------------------------------------------------------------------------- #
# 1) HF model weights                                                          #
# --------------------------------------------------------------------------- #
declare -A FAILED=()
for repo in "${HF_REPOS[@]}"; do
  name="${repo##*/}"
  dir="$MODELS_DIR/$name"
  if is_repo_done "$dir"; then
    log "✓ $name  already complete — skipping"
    continue
  fi
  log "── $repo  →  $dir"
  run_retry "hf download $repo" \
    env HF_HUB_DOWNLOAD_TIMEOUT="$HF_TIMEOUT" HF_HUB_ENABLE_HF_TRANSFER="$HF_XFER" \
      hf download "$repo" --local-dir "$dir" --max-workers "$HF_WORKERS" \
    || FAILED["$name"]=1
done

# --------------------------------------------------------------------------- #
# 2) Docker images (arm64) — pull, then save each to a tar for the Sparks      #
# --------------------------------------------------------------------------- #
if ! command -v docker >/dev/null 2>&1; then
  log "WARN: docker not found — skipping all images. Install docker, or pull manually."
  FAILED["image"]=1
fi

if command -v docker >/dev/null 2>&1; then
  for entry in "${IMAGES[@]}"; do
    ref="${entry%%|*}"          # e.g. vllm/vllm-openai:qwen4
    tarname="${entry##*|}"      # e.g. vllm-openai-qwen4.tar
    IMG_TAR="$IMAGES_DIR/$tarname"
    PART="$IMG_TAR.part"        # write to a .part file; promote only after validation
    if is_tar_ok "$IMG_TAR"; then
      log "✓ $tarname present and valid — skipping pull/save"
      continue
    fi
    log "… $tarname missing or invalid — (re)pulling + saving"
    # --platform linux/arm64: correct whether this box is x86_64 or arm64.
    if run_retry "docker pull $ref" \
        docker pull --platform linux/arm64 "$ref"; then
      if run_retry "docker save → $tarname" \
          docker save "$ref" -o "$PART"; then
        if is_tar_ok "$PART"; then
          mv -f "$PART" "$IMG_TAR"
          log "✓ $tarname saved and validated"
        else
          log "✗ $tarname saved but FAILED validation (truncated?) — will retry next run"
          rm -f "$PART" 2>/dev/null
          FAILED["$tarname"]=1
        fi
      else
        rm -f "$PART" 2>/dev/null
        FAILED["$tarname"]=1
      fi
    else
      FAILED["$tarname"]=1
    fi
  done
fi

# --------------------------------------------------------------------------- #
# 3) Verify + summary                                                           #
# --------------------------------------------------------------------------- #
ok=0; bad=0
log "----------------------------------------"
log "VERIFICATION"
for repo in "${HF_REPOS[@]}"; do
  name="${repo##*/}"; dir="$MODELS_DIR/$name"
  if is_repo_done "$dir"; then
    log "  ✓ $name   $(du -sh "$dir" 2>/dev/null | cut -f1)   $(ls -1 "$dir" 2>/dev/null | wc -l) files"
    ok=$((ok+1))
  else
    log "  ✗ $name   MISSING / incomplete"; bad=$((bad+1))
  fi
done
for entry in "${IMAGES[@]}"; do
  ref="${entry%%|*}"; tarname="${entry##*|}"
  if is_tar_ok "$IMAGES_DIR/$tarname"; then
    log "  ✓ image     $(du -sh "$IMAGES_DIR/$tarname" 2>/dev/null | cut -f1)   $ref   (validated)"; ok=$((ok+1))
  else
    log "  ✗ image     MISSING / INVALID ($tarname)"; bad=$((bad+1))
  fi
done
log "----------------------------------------"
log "DONE   ok=$ok  incomplete=$bad   log=$LOG_FILE"
if (( bad > 0 )); then log "Re-run the script to resume whatever is still missing."; fi
exit 0
