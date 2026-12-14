# DeepSeek-V4-Flash — 284B/13B MoE, 156 GB (0731 official release), 2× DGX Spark (TP2).
# Source: official vLLM recipe `deepseek-ai/DeepSeek-V4-Flash` (variant "FP8 (0731)",
# hardware dgx_spark_gb10) — see recipes/models/deepseek-ai/DeepSeek-V4-Flash.yaml.
#   dspark k=5 (Spark override), b12x moe/linear backends, instanttensor loader,
#   deepseek_v4 tokenizer/tool/reasoning parsers, thinking on by default (effort high).
# IMAGE ADAPTATION (our build): the recipe's `--attention-backend B12X_MLA_SPARSE`
# name is NOT registered in our image (2026-11-02) — `B12X` resolves to the same
# sparse-MLA implementation, so we use `B12X` in both places.
# 1M context (MLA, tiny KV). 0731 has NO MTP head — spec decode is dspark or off.
SERVED_NAME="deepseek-v4-flash"
MODEL_DIR="/storage/vllm-assets/models/DeepSeek-V4-Flash-0731"
IMAGE="eugr/spark-vllm-b12x:nightly-20261102"
NODES=2
ENGINE_TIMEOUT=1800
CTX_HINT="1M"
# MODE: dspark (default) | none
# Fallback checkpoint (preview weights, also carries the dspark module):
#   MODEL_DIR=/storage/vllm-assets/models/DeepSeek-V4-Flash-DSpark

MODEL_ENV=(
  "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  "CUTE_DSL_ARCH=sm_121a"
  "VLLM_USE_AOT_COMPILE=1"
  "VLLM_USE_BREAKABLE_CUDAGRAPH=0"
  "VLLM_USE_MEGA_AOT_ARTIFACT=-1"
  "VLLM_MEMORY_PROFILE_INCLUDE_ATTN=1"
  "VLLM_USE_FLASHINFER_SAMPLER=1"
  "VLLM_USE_B12X_WO_PROJECTION=1"
  "VLLM_USE_B12X_MHC=1"
  "VLLM_USE_B12X_FP8_GEMM=1"
  "VLLM_USE_B12X_MOE=1"
  "VLLM_USE_B12X_SPARSE_INDEXER=1"
  "VLLM_USE_V2_MODEL_RUNNER=1"
  "B12X_MLA_SM120_UNIFIED=1"
  "B12X_MOE_FORCE_A8=1"
  "NCCL_SOCKET_IFNAME=$CONNECTX_IF"
  "NCCL_IB_HCA=$IB_IF"
  "NCCL_IB_DISABLE=0"
  "NCCL_IGNORE_CPU_AFFINITY=1"
  "GLOO_SOCKET_IFNAME=$CONNECTX_IF"
  "TP_SOCKET_IFNAME=$CONNECTX_IF"
  "OMPI_MCA_btl_tcp_if_include=$CONNECTX_IF"
  "UCX_NET_DEVICES=$CONNECTX_IF"
  "MN_IF_NAME=$CONNECTX_IF"
)

MODEL_ARGS=(
  --trust-remote-code
  --tensor-parallel-size 2
  --kv-cache-dtype fp8
  --block-size 256
  --max-num-seqs 8
  --max-num-batched-tokens 8192
  --gpu-memory-utilization 0.85
  --enable-prefix-caching
  --default-chat-template-kwargs.thinking=true
  --default-chat-template-kwargs.reasoning_effort=high
  # NOTE: the official recipe uses --load-format instanttensor, but the b12x image
  # (2026-11-02) ships an InstantTensor that lacks _determine_buffer_size — it
  # ABORTS with "does not expose the metadata layout needed for index-aware
  # loading" (confirmed 2026-12-09). Default (safetensors) loading works.
  --moe-backend b12x
  --linear-backend b12x
  --attention-backend B12X
  --max-cudagraph-capture-size 64
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}'
  --tokenizer-mode deepseek_v4
  --tool-call-parser deepseek_v4
  --enable-auto-tool-choice
  --reasoning-parser deepseek_v4
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}'
)

case "${MODE:-dspark}" in
  none|off)
    : # no speculative decoding
    ;;
  dspark)
    MODEL_ARGS+=(--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","attention_backend":"B12X"}')
    ;;
  mtp)
    # MTP k=2 — only the DSpark-preview / FP8-preview checkpoints carry an MTP head.
    MODEL_DIR="/storage/vllm-assets/models/DeepSeek-V4-Flash-DSpark"
    MODEL_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":2}')
    ;;
  *)
    echo "unknown MODE '$MODE' (dspark|none|mtp)" >&2; exit 1 ;;
esac
