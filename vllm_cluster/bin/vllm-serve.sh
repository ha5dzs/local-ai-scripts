#!/usr/bin/env bash
# vllm-serve.sh — start/stop/status the "big guns" vLLM cluster on the 2× DGX Spark.
#
# One model at a time (first-come-first-served alongside Ollama).
#   2-node models: head = rank 0 + API (:8000), worker = rank 1 --headless
#   1-node models: served on the head (the fixed endpoint is 192.168.42.11:8000)
#
# Model recipes live in bin/models/<name>.sh and define:
#   SERVED_NAME, MODEL_DIR, IMAGE, NODES (1|2), ENGINE_TIMEOUT (s)
#   MODEL_ENV=(KEY=VAL ...), MODEL_ARGS=(vllm serve flags ...)
#   optional: MODE handling (e.g. DeepSeek spec-decode mode, GLM ctx size)
#
# Usage:
#   vllm-serve.sh list                          # available models
#   vllm-serve.sh start <model> [mode] [--no-wait]
#   vllm-serve.sh use <model> [mode] [--no-wait] # Ollama-style switch: stop whatever
#                                                # is on :8000, start the new model,
#                                                # wait for healthy
#   vllm-serve.sh stop <model>
#   vllm-serve.sh status [model]
#   vllm-serve.sh logs <model> [-w] [-n LINES]   # -w = worker container too
#   vllm-serve.sh probe <model>                  # one tiny chat completion
#
# Agent-executable (no sudo). Container: vllm-serve on each node.
set -uo pipefail

ASSETS=/storage/vllm-assets
MODELS_DIR="$ASSETS/bin/models"
LOG_DIR="$ASSETS/logs"

# --- cluster constants (verified 2026-12-09) --------------------------------
HEAD_IP=192.168.42.11                 # head, management
WORKER_HOST="volciclab@192.168.42.12"  # worker, management
MASTER_ADDR=192.168.43.11              # head's ConnectX IP (rendezvous)
MASTER_PORT=29501
API_HOST=0.0.0.0
API_PORT=8000
CONNECTX_IF=enp1s0f1np1                # both nodes
IB_IF=rocep1s0f1                       # both nodes (ACTIVE)
SSH_KEY="$HOME/.ssh/id_ed25519_shared"
CONTAINER_NAME=vllm-serve

# --- defaults, overridable per model -----------------------------------------
SERVED_NAME="" MODEL_DIR="" IMAGE="" NODES=1 ENGINE_TIMEOUT=1200
MODEL_ENV=() MODEL_ARGS=()
# MODE is set per-call in cmd_start (e.g. deepseek "dspark", glm "1m") — the
# model recipe files read ${MODE:-...} when sourced.

log()  { printf '[vllm-serve] %s\n' "$*"; }
die()  { printf '[vllm-serve] ERROR: %s\n' "$*" >&2; exit 1; }

worker_ssh() { ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_HOST" "$@"; }

port_in_use() { ss -ltn 2>/dev/null | grep -q ":$API_PORT "; }

running_container() { docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; }

worker_container() { worker_ssh "docker ps -a --filter name=^/${CONTAINER_NAME}\$ --format '{{.Names}}:{{.Status}}'" 2>/dev/null; }

# --- load a model recipe ------------------------------------------------------
load_model() {
  local name="$1"
  local f
  for f in "$MODELS_DIR/$name.sh" "$MODELS_DIR/${name}.sh"; do :; done
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name' (see: vllm-serve.sh list)"
  # shellcheck disable=SC1090
  source "$MODELS_DIR/$name.sh"
  [ -n "$SERVED_NAME" ] || SERVED_NAME="$name"
  [ -n "$IMAGE" ] || die "model '$name' does not set IMAGE"
  [ -d "$MODEL_DIR" ] || die "model dir missing: $MODEL_DIR"
}

# --- docker command builder ----------------------------------------------------
build_docker_cmd() {
  local rank="$1"
  local -a c=(docker run -d --pull never --init \
    --name "$CONTAINER_NAME" \
    --privileged --gpus all --ipc host --network host \
    --shm-size=16g \
    --ulimit nofile=1048576:1048576 \
    --ulimit memlock=-1 --ulimit stack=67108864)
  local e
  for e in "${MODEL_ENV[@]:-}"; do [ -n "$e" ] && c+=(-e "$e"); done
  c+=(-v "$ASSETS:/storage/vllm-assets" \
      -v "$HOME/.cache/vllm:/root/.cache/vllm" \
      -v "$HOME/.triton:/root/.triton" \
      -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
      -v "$HOME/.cache/b12x:/root/.cache/b12x")
  c+=(--entrypoint vllm "$IMAGE" serve "$MODEL_DIR" \
      --host "$API_HOST" --port "$API_PORT" --served-model-name "$SERVED_NAME")
  local a
  for a in "${MODEL_ARGS[@]:-}"; do [ -n "$a" ] && c+=("$a"); done
  if [ "$NODES" = "2" ]; then
    c+=(--nnodes 2 --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT")
    if [ "$rank" = "1" ]; then c+=(--node-rank 1 --headless); else c+=(--node-rank 0); fi
  fi
  local out="" x
  for x in "${c[@]}"; do out+="$(printf '%q ' "$x")"; done
  printf '%s' "$out"
}

container_alive() { docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .; }

health_code() { curl -s -o /dev/null -m 5 -w '%{http_code}' "http://127.0.0.1:$API_PORT/health" 2>/dev/null || echo 000; }

wait_ready() {
  local deadline=$(( $(date +%s) + ENGINE_TIMEOUT ))
  log "waiting for the engine (timeout ${ENGINE_TIMEOUT}s)…"
  while :; do
    [ "$(date +%s)" -gt "$deadline" ] && die "engine not ready after ${ENGINE_TIMEOUT}s — check: vllm-serve.sh logs $1"
    if ! container_alive; then
      echo '--- last 40 log lines ---'; docker logs --tail 40 "$CONTAINER_NAME" 2>&1
      die "container died during startup"
    fi
    [ "$(health_code)" = "200" ] && { log "engine ready."; return 0; }
    sleep 5
  done
}

# --- commands ------------------------------------------------------------------
cmd_list() {
  printf '%-22s %-4s %-12s %s\n' "MODEL" "NODES" "CTX-CLASS" "IMAGE"
  local f base
  for f in "$MODELS_DIR"/*.sh; do
    base=$(basename "$f" .sh)
    # shellcheck disable=SC1090
    ( source "$f"; printf '%-22s %-4s %-12s %s\n' "$SERVED_NAME" "$NODES" "${CTX_HINT:-}" "$IMAGE" )
  done
}

cmd_start() {
  local name="${1:?model name required}" mode="${2:-}" no_wait="${3:-}"
  # tolerate --no-wait in either flag slot (the systemd unit calls: start <model> --no-wait)
  [ "$mode" = "--no-wait" ] && { no_wait="$mode"; mode=""; }
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name' (see: vllm-serve.sh list)"
  # re-source with MODE set
  MODE="$mode" # shellcheck disable=SC1090
  source "$MODELS_DIR/$name.sh"
  [ -n "$SERVED_NAME" ] || SERVED_NAME="$name"
  [ -n "$IMAGE" ] || die "model '$name' does not set IMAGE"
  [ -d "$MODEL_DIR" ] || die "model dir missing: $MODEL_DIR"
  MODE="$mode"

  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image not loaded locally: $IMAGE (docker load -i $ASSETS/images/<tar>)"

  if port_in_use; then
    die "port $API_PORT is already in use (another vLLM model or a different service?). Stop it first — one model at a time."
  fi
  if running_container; then
    die "a vllm-serve container is already running. Stop it first: vllm-serve.sh stop <model>"
  fi

  log "starting $name (served as '$SERVED_NAME') on $NODES node(s), image $IMAGE"
  if [ "$NODES" = "2" ]; then
    log "worker: rank 1 (headless)"
    local wcmd
    wcmd=$(build_docker_cmd 1)
    worker_ssh "docker rm -f $CONTAINER_NAME >/dev/null 2>&1; true"
    if ! worker_ssh "cd / && $wcmd"; then die "worker container failed to start — see: vllm-serve.sh logs $name -w"; fi
    sleep 5
  fi

  log "head: rank $([ "$NODES" = 2 ] && echo 0 || echo 'n/a (single node)')"
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1
  local hcmd
  hcmd=$(build_docker_cmd 0)
  if ! eval "$hcmd"; then die "head container failed to start — see: vllm-serve.sh logs $name"; fi

  if [ "$no_wait" = "--no-wait" ]; then
    log "--no-wait: started in background. Check with: vllm-serve.sh status $name"
    return 0
  fi
  wait_ready "$name"
  log "models: $(curl -s -m 10 "http://127.0.0.1:$API_PORT/v1/models" | tr -d '\n')"
  log "endpoint: http://$HEAD_IP:$API_PORT/v1"
}

# --- use: Ollama-style switch (stop current engine, start the requested one) --
cmd_use() {
  local name="${1:?model name required}" mode="${2:-}" no_wait="${3:-}"
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name' (see: vllm-serve.sh list)"

  local serving=""
  [ "$(health_code)" = "200" ] && \
    serving=$(curl -s -m 5 "http://127.0.0.1:$API_PORT/v1/models" | \
      python3 -c 'import sys,json;d=json.load(sys.stdin).get("data",[]);print(d[0]["id"] if d else "")' 2>/dev/null)

  if running_container || [ -n "$(worker_container)" ] || port_in_use; then
    log "switching ${serving:+from '$serving' }-> '$name' — stopping the current engine on both nodes…"
    worker_ssh "docker rm -f $CONTAINER_NAME >/dev/null 2>&1; true"
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1
    local i=0
    while port_in_use && [ "$i" -lt 30 ]; do sleep 2; i=$((i+1)); done
    port_in_use && die "port $API_PORT still busy after teardown — check: vllm-serve.sh status"
    log "previous engine stopped; starting $name…"
  fi

  cmd_start "$name" "$mode" "$no_wait"
}

cmd_stop() {
  local name="${1:?model name required}"
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name'"
  # shellcheck disable=SC1090
  source "$MODELS_DIR/$name.sh"
  log "stopping $name…"
  if [ "${NODES:-1}" = "2" ]; then
    worker_ssh "docker rm -f $CONTAINER_NAME >/dev/null 2>&1; true"
  fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 && log "stopped."
}

cmd_status() {
  local name="${1:-}"
  if [ -n "$name" ] && [ -f "$MODELS_DIR/$name.sh" ]; then
    # shellcheck disable=SC1090
    source "$MODELS_DIR/$name.sh"
    log "model: $SERVED_NAME (dir: $MODEL_DIR, image: $IMAGE, nodes: ${NODES:-1})"
  fi
  echo '--- head containers ---'
  docker ps -a --filter name="$CONTAINER_NAME" --format 'table {{.Names}}\t{{.Status}}\t{{.RunningFor}}'
  if [ "${NODES:-1}" = "2" ] || [ -z "$name" ]; then
    echo '--- worker containers ---'
    worker_ssh "docker ps -a --filter name=$CONTAINER_NAME --format 'table {{.Names}}\t{{.Status}}'" 2>/dev/null || log '(worker unreachable)'
  fi
  echo '--- port 8000 ---'
  ss -ltn 2>/dev/null | grep ":$API_PORT " || echo '  (nothing listening)'
  echo '--- health ---'
  local code; code=$(health_code)
  if [ "$code" = "200" ]; then
    log "healthy. served models:"
    curl -s -m 10 "http://127.0.0.1:$API_PORT/v1/models" | python3 -c 'import sys,json;[print("   -",m["id"]) for m in json.load(sys.stdin).get("data",[])]' 2>/dev/null || true
  else
    log "not healthy (http $code)"
  fi
}

cmd_logs() {
  local name="${1:?model name required}" follow=1 tail=100
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      -w) WORKER_LOGS=1; shift ;;
      -n) tail="${2:?}"; shift 2 ;;
      *) shift ;;
    esac
  done
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name'"
  # shellcheck disable=SC1090
  source "$MODELS_DIR/$name.sh"
  echo "=== head: $CONTAINER_NAME ==="
  if [ -n "${WORKER_LOGS:-}" ] && [ "${NODES:-1}" = "2" ]; then
    worker_ssh "docker logs --tail $tail -f $CONTAINER_NAME" 2>/dev/null &
    local wp=$!
  fi
  docker logs --tail "$tail" -f "$CONTAINER_NAME" 2>&1
  [ -n "${wp:-}" ] && wait "$wp" 2>/dev/null
}

cmd_probe() {
  local name="${1:?model name required}"
  [ -f "$MODELS_DIR/$name.sh" ] || die "unknown model '$name'"
  # shellcheck disable=SC1090
  source "$MODELS_DIR/$name.sh"
  [ "$(health_code)" = "200" ] || die "engine not healthy (see: vllm-serve.sh status $name)"
  log "probing $SERVED_NAME …"
  local out
  out=$(curl -s -m 600 "http://127.0.0.1:$API_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":512}") \
    || die "probe failed"
  python3 - "$out" <<'EOF'
import sys, json
b = json.loads(sys.argv[1])
ch = b.get("choices", [{}])[0].get("message", {})
print("reasoning:", (ch.get("reasoning") or "")[:300])
print("answer:   ", (ch.get("content") or "")[:300])
u = b.get("usage") or {}
if u: print("usage:", u)
EOF
}

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; }

main() {
  local cmd="${1:-help}"; shift || true
  case "$cmd" in
    list|models)        cmd_list "$@" ;;
    start)              cmd_start "$@" ;;
    use)                cmd_use "$@" ;;
    stop)               cmd_stop "$@" ;;
    status)             cmd_status "$@" ;;
    logs)               cmd_logs "$@" ;;
    probe)              cmd_probe "$@" ;;
    help|-h|--help)     usage ;;
    *) usage; exit 1 ;;
  esac
}
main "$@"
