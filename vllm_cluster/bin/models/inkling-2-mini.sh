# Inkling 2 Mini (thinkingmachines) — 26.4B looped MoE (3.5B active), fits ONE Spark (TP1).
# Source: official recipe (recipes.vllm.ai/thinkingmachines/Inkling-2-Mini):
#   TP1, inkling reasoning + tool parsers, DSpark speculator bundled in the
#   checkpoint (k=7, probabilistic). Official recipe caps Spark context at
#   262144, but our live test shows 1M works (see MODE note below).
# Requires vLLM >= 0.35.0. CONFIRMED 2026-12-09: the b12x image (2026-11-02)
# does NOT know model_type `inkling2_loop` (checkpoint arch
# `Inkling2LoopForConditionalGeneration`) — it ABORTS at startup. The nightly
# image HAS the arch in its vLLM registry → this is the image to use.
# MODE: 1m (DEFAULT, VERIFIED LIVE 2026-12-09 — dspark + 1M ctx)
#       1m-plain (1M ctx, no spec decode)
#       dspark (256K + dspark) | none (256K, no spec decode) — fallbacks
# Official recipe caps context at 256K on Spark, but 1M fits memory-wise
# (19 GB weights + ~48 GB KV @1M < 128 GB) and is verified live
# (max_model_len 1048576, probe + tool calls OK 2026-12-09).
SERVED_NAME="inkling-2-mini"
MODEL_DIR="/storage/vllm-assets/models/Inkling-2-Mini"
IMAGE="vllm/vllm-openai:nightly"
NODES=1
ENGINE_TIMEOUT=900
CTX_HINT="1M (256K via mode)"

MODEL_ENV=(
  "VLLM_WORKER_MULTIPROC_METHOD=spawn"
)

CTX=1048576
SPEC=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
case "${MODE:-1m}" in
  1m|default)
    CTX=1048576
    SPEC=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
    ;;
  1m-plain)
    CTX=1048576
    SPEC=()
    ;;
  dspark)
    CTX=262144
    SPEC=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
    ;;
  none|off)
    CTX=262144
    SPEC=()
    ;;
  *) echo "unknown MODE '$MODE' (1m|1m-plain|dspark|none)" >&2; exit 1 ;;
esac

MODEL_ARGS=(
  --trust-remote-code
  --tensor-parallel-size 1
  --max-model-len "$CTX"
  --reasoning-parser inkling
  --tool-call-parser inkling
  --enable-auto-tool-choice
  "${SPEC[@]}"
)
