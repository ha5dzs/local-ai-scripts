# Qwen4-35B-A3B (Qwen) — 35B/3B-active MoE, ~57 GB FP8, fits ONE Spark (TP1, on the head).
# Source: official Spark (GB10) recipe (AGENTS.md model notes):
#   trust-remote-code, prefix caching, TP1, auto ctx, flashinfer autotune off,
#   KV fp8 on GB10 (nvfp4 in the generic recipe), indexer KV fp8, util 0.75,
#   qwen4 tool + reasoning parsers, MTP k=3 spec decode.
# b12x (2026-11-02) predates Qwen4 → dedicated image vllm/vllm-openai:qwen4
# (fallback vllm/vllm-openai:nightly).
# MODE: full (default) | lmo (vision encoder off, --language-model-only) | nospec
# First start can be slow: VLLM_ENGINE_READY_TIMEOUT_S=1800.
SERVED_NAME="qwen4-35b-a3b"
MODEL_DIR="/storage/vllm-assets/models/Qwen4-35B-A3B-FP8"
IMAGE="vllm/vllm-openai:qwen4"
NODES=1
ENGINE_TIMEOUT=1800
CTX_HINT="1M"

MODEL_ENV=(
  "VLLM_ENGINE_READY_TIMEOUT_S=1800"
)

MODEL_ARGS=(
  --trust-remote-code
  --enable-prefix-caching
  --tensor-parallel-size 1
  --max-model-len auto
  --disable-flashinfer-autotune
  --kv-cache-dtype fp8
  --attention-config.indexer_kv_dtype fp8
  --gpu-memory-utilization 0.75
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

case "${MODE:-full}" in
  full)
    MODEL_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
    ;;
  lmo)
    MODEL_ARGS+=(--language-model-only
      --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
    ;;
  nospec)
    : ;;
  *) echo "unknown MODE '$MODE' (full|lmo|nospec)" >&2; exit 1 ;;
esac
