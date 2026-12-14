# GLM 5.3 Flash (z-ai) — 166 GB FP4, 2× DGX Spark (TP2).
# Source: NVIDIA "Serve LLMs with vLLM Across DGX Sparks" playbook (Advanced,
# GLM 5.3 Flash on two 128 GB Sparks) + model README 1M-ctx recipe.
# Image: eugr/spark-vllm-b12x (B12X attention/linear/moE, MTP, glm45/glm47 parsers).
SERVED_NAME="glm-5.3-flash"
MODEL_DIR="/storage/vllm-assets/models/GLM-5.3-Flash-FP4-Local"
IMAGE="eugr/spark-vllm-b12x:nightly-20261102"
NODES=2
ENGINE_TIMEOUT=1800
CTX_HINT="1M (500K via mode)"

MODEL_ENV=(
  "CUTE_DSL_ARCH=sm_121a"
  "SAFETENSORS_FAST_GPU=1"
  "VLLM_ENABLE_ROCE_ALLREDUCE=1"
  "VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB"
  "NCCL_BUFFSIZE=1048576"
  "NCCL_MAX_CTAS=8"
  "NCCL_SOCKET_IFNAME=$CONNECTX_IF"
  "NCCL_IB_HCA=$IB_IF"
  "NCCL_IB_DISABLE=0"
  "NCCL_IGNORE_CPU_AFFINITY=1"
  "GLOO_SOCKET_IFNAME=$CONNECTX_IF"
  "TP_SOCKET_IFNAME=$CONNECTX_IF"
  "OMPI_MCA_btl_tcp_if_include=$CONNECTX_IF"
  "UCX_NET_DEVICES=$CONNECTX_IF"
  "MN_IF_NAME=$CONNECTX_IF"
  "VLLM_WORKER_MULTIPROC_METHOD=spawn"
  "VLLM_SSM_CONV_STATE_LAYOUT=DS"
  "VLLM_USE_AOT_COMPILE=1"
  "VLLM_USE_MEGA_AOT_ARTIFACT=1"
  "VLLM_USE_V2_MODEL_RUNNER=1"
  "VLLM_ENABLE_PCIE_ALLREDUCE=0"
  "B12X_POLICY_MODE=auto"
  "VLLM_B12X_MOE_FP4_FORCE_A16=1"
  "B12X_W4A16_A4_PREFILL=1"
)

MODEL_ARGS=(
  --trust-remote-code
  --tensor-parallel-size 2
  --pipeline-parallel-size 1
  --mamba-cache-mode align
  --enable-prefix-caching
  --enable-chunked-prefill
  --dtype bfloat16
  --kv-cache-dtype fp8
  --quantization modelopt_mixed
  --attention-backend B12X
  --block-size 256
  --moe-backend b12x
  --linear-backend b12x
  --no-enable-flashinfer-autotune
  --load-format b12x
  --max-num-seqs 4
  --max-num-batched-tokens 4096
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"moe_backend":"humming","attention_backend":"B12X"}'
  --reasoning-parser glm45
  --tool-call-parser glm47
  --enable-auto-tool-choice
  --gpu-memory-utilization 0.87
)

# MODE: 1m (default, VERIFIED LIVE 2026-12-09) | 500k (fallback)
# 1M mode: official 1M-context recipe (model README) — hybrid linear-attention
# keeps KV tiny (~7.6 GB budget). --cp-kv-cache-interleave-size 4 is REQUIRED
# with DCP=2 in this build ("GLM C4 DCP requires cp_kv_cache_interleave_size
# to be divisible by 4", pooled_indexer.py).
case "${MODE:-1m}" in
  1m|ctx1m|1048576|default)
    MODEL_ARGS+=(--max-model-len 1048576 --kv-cache-memory-bytes 7650410496 --decode-context-parallel-size 2 --cp-kv-cache-interleave-size 4)
    ;;
  500k|ctx500k|500000)
    MODEL_ARGS+=(--max-model-len 500000 --decode-context-parallel-size 1)
    ;;
  *) echo "unknown MODE '$MODE' (1m|500k)" >&2; exit 1 ;;
esac
