# Qwen3.8 Flash-Next (nvidia) — 96 GB FP4, fits ONE 128 GB Spark (TP1).
# Source: NVIDIA 2×64 GB recipe from the cluster playbook (TP2 → TP1 on one 128 GB
# Spark; the model card documents a single-Spark recipe with this b12x image).
# 256K hard context cap (YaRN). b12x image: qwen3/qwen3_xml parsers, MTP, GDN kernels.
SERVED_NAME="qwen3.8-flash-next"
MODEL_DIR="/storage/vllm-assets/models/Qwen3.8-Flash-Next-FP4-Local"
IMAGE="eugr/spark-vllm-b12x:nightly-20261102"
NODES=1
ENGINE_TIMEOUT=1200
CTX_HINT="256K (cap)"

MODEL_ENV=(
  "VLLM_PLE_TABLE_MEMORY=disk"
  "CUTE_DSL_ARCH=sm_121a"
  "SAFETENSORS_FAST_GPU=1"
  "VLLM_WORKER_MULTIPROC_METHOD=spawn"
  "VLLM_SSM_CONV_STATE_LAYOUT=DS"
  "VLLM_USE_AOT_COMPILE=1"
  "VLLM_USE_MEGA_AOT_ARTIFACT=1"
  "VLLM_USE_V2_MODEL_RUNNER=1"
  "B12X_POLICY_MODE=auto"
  "NCCL_BUFFSIZE=1048576"
  "NCCL_MAX_CTAS=8"
  "B12X_WEIGHTS_COMPILE_WORKERS=4"
  "B12X_STATE_COMPILE_WORKERS=4"
  "B12X_BIND_COMPILE_WORKERS=4"
  "VLLM_B12X_MOE_FP4_FORCE_A16=1"
  "B12X_W4A16_A4_PREFILL=1"
)

MODEL_ARGS=(
  --trust-remote-code
  --tensor-parallel-size 1
  --mamba-cache-mode align
  --enable-prefix-caching
  --enable-chunked-prefill
  --dtype bfloat16
  --kv-cache-dtype fp8
  --quantization modelopt_mixed
  --block-size 16
  --load-format b12x
  --max-model-len 262144
  --max-num-seqs 8
  --max-num-batched-tokens 2048
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
  --gdn-decode-kernel b12x
  --linear-backend b12x
  --moe-backend b12x
  --no-enable-flashinfer-autotune
  --mm-encoder-tp-mode data
  --reasoning-parser qwen3
  --tool-call-parser qwen3_xml
  --enable-auto-tool-choice
  --compilation-config '{"pass_config":{"fuse_act_quant":true},"max_cudagraph_capture_size":40,"cudagraph_capture_sizes":[1,2,4,5,8,10,16,20,24,32,40]}'
  --mm-processor-cache-gb 0
  --limit-mm-per-prompt '{"image":1}'
  --gpu-memory-utilization 0.8
)

# NOTE: the official single-Spark recipe has NO --kv-cache-memory-bytes cap
# (verified against the model README 2026-12-09). The 3G cap from the 2×64GB
# cluster playbook is wrong here: 256K ctx needs 4.93 GiB KV, and vLLM aborts
# ("KV cache ... larger than the available KV cache memory (3.0 GiB)").
# With util 0.8 on 128 GB, ~6.4 GB remains for KV after the 96 GB weights.

# NOTE: 2-node TP2 is optional for this model (96 GB < 128 GB) and unverified;
# the single-node recipe above is the documented path.
