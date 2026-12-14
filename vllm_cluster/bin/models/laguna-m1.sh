# Laguna M.1 (poolside) — 225B/23B MoE, 130 GB NVFP4, 2× DGX Spark (TP2).
# Source: local dual-GB10 reference implementation laguna-m1-nvfp4-sm121-vllm
# (scripts/laguna-m1-launch.sh — its OWN GHCR runtime) + official recipe
# (recipes: poolside/Laguna-M.1, poolside_v1 parsers, enable_thinking).
# UNVERIFIED on our b12x image — the reference repo used its own runtime.
# 256K hard context cap (YaRN).
# LIVE-VERIFIED 2026-12-09 (findings):
#   1. NVFP4 KV cache is UNSUPPORTED in our image — no attention backend accepts
#      kv_cache_dtype=nvfp4 ("No valid attention backend found ... FLASH_ATTN/
#      FLASHINFER/TRITON_ATTN/FLEX_ATTENTION/TURBOQUANT: kv_cache_dtype not
#      supported"). The reference's own GHCR runtime had a backend for it.
#      -> use MODE fp8kv (default now).
#   2. VLLM_NVFP4_GEMM_BACKEND is NOT a vLLM env var in our build (reference-
#      runtime specific, no-op here). NVFP4 dense GEMM still routes through
#      flashinfer cutlass JIT (fp4_gemm_cutlass_sm120), which ninja-compiled
#      with -j16 and got OOM-KILLED (exit 137) during weight loading.
#      -> MAX_JOBS=4 caps the compile parallelism.
SERVED_NAME="laguna-m1"
MODEL_DIR="/storage/vllm-assets/models/Laguna-M.1-NVFP4"
IMAGE="eugr/spark-vllm-b12x:nightly-20261102"
NODES=2
ENGINE_TIMEOUT=1800
CTX_HINT="256K (cap)"
# MODE: fp8kv (default — eager + fp8 KV) | cudagraph (PIECEWISE + fp8 KV)
#       nvfp4kv (reference setting; aborts on our image, see findings above)

MODEL_ENV=(
  "TORCH_CUDA_ARCH_LIST=12.1a"
  "VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass"
  # cap flashinfer JIT (ninja) parallelism — -j16 OOM-killed mid-compile under
  # 130 GB weight load (exit 137, live-verified 2026-12-09)
  "MAX_JOBS=4"
  "FLASHINFER_DISABLE_VERSION_CHECK=1"
  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1"
  "NCCL_IB_DISABLE=0"
  "NCCL_SOCKET_IFNAME=$CONNECTX_IF"
  "NCCL_IB_HCA=$IB_IF"
  "NCCL_IB_GID_INDEX=3"
  "NCCL_IB_TIMEOUT=22"
  "NCCL_IGNORE_CPU_AFFINITY=1"
  "TORCH_NCCL_ASYNC_ERROR_HANDLING=1"
  "GLOO_SOCKET_IFNAME=$CONNECTX_IF"
  "TP_SOCKET_IFNAME=$CONNECTX_IF"
)

# KV dtype: fp8 (default — the ONLY KV dtype our image's attention backends
# accept for this model) or nvfp4 (reference-runtime feature, will abort here).
KV_DTYPE="fp8"
EXTRA=()
case "${MODE:-fp8kv}" in
  fp8kv|eager|eager-fp8kv)
    EXTRA+=(--enforce-eager)
    ;;
  cudagraph)
    EXTRA+=(--compilation-config '{"cudagraph_mode":"PIECEWISE","custom_ops":["all"]}')
    ;;
  nvfp4kv)
    KV_DTYPE="nvfp4"
    EXTRA+=(--enforce-eager)
    ;;
  *)
    echo "unknown MODE '$MODE' (fp8kv|cudagraph|nvfp4kv)" >&2; exit 1 ;;
esac

MODEL_ARGS=(
  --trust-remote-code
  --tensor-parallel-size 2
  --disable-custom-all-reduce
  --gpu-memory-utilization 0.82
  --max-model-len 262144
  --max-num-seqs 4
  --max-num-batched-tokens 4096
  --kv-cache-dtype "$KV_DTYPE"
  --block-size 256
  --load-format safetensors
  --enable-auto-tool-choice
  --tool-call-parser poolside_v1
  --reasoning-parser poolside_v1
  --default-chat-template-kwargs '{"enable_thinking": true}'
  "${EXTRA[@]}"
)
