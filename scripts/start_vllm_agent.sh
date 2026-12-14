#!/usr/bin/env bash
# One-click vLLM launcher for agent_study on kml-dtmachine-19445-prod (L20 46GB).
# Reuses the existing live_subtitle_demo vLLM .venv & offline caches without modifying it.
#
# Usage:
#   bash scripts/start_vllm_agent.sh                 # start Qwen3.5-9B in background
#   bash scripts/start_vllm_agent.sh stop            # stop running server
#   bash scripts/start_vllm_agent.sh status          # check server status
#   bash scripts/start_vllm_agent.sh logs            # tail server logs
#
# Override model/port/context via env vars, e.g.:
#   MODEL_PATH=/path/to/Qwen2.5-3B-Instruct SERVED_NAME=qwen2.5-3b bash scripts/start_vllm_agent.sh

set -euo pipefail

ACTION="${1:-start}"

D="/locallife_ikki/merchant_data/live_subtitle_demo"
VLLM_BIN="/home/merchant/merchant-ai/scenarios/live_subtitle_demo/.venv/bin/vllm"

MODEL_PATH="${MODEL_PATH:-$D/models/Qwen3.5-9B}"
SERVED_NAME="${SERVED_NAME:-qwen3.5-9b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18080}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="$REPO_DIR/.vllm_run"
PID_FILE="$RUN_DIR/vllm.pid"
LOG_FILE="$RUN_DIR/vllm.log"

mkdir -p "$RUN_DIR"

export HF_HOME="$D/cache/huggingface"
export VLLM_CACHE_ROOT="$D/cache/vllm"
export TRITON_CACHE_DIR="$D/cache/triton"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export no_proxy="localhost,127.0.0.1"
export PYTHONNOUSERSITE=1

stop_server() {
    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid="$(cat "$PID_FILE")"
        if kill -0 "$pid" 2>/dev/null; then
            echo "Stopping vLLM (PID $pid)..."
            kill "$pid"
            for _ in $(seq 1 15); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 1
            done
            kill -9 "$pid" 2>/dev/null || true
            echo "Stopped."
        else
            echo "Process $pid is not running."
        fi
        rm -f "$PID_FILE"
    else
        echo "No PID file found at $PID_FILE."
    fi
}

status_server() {
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "vLLM is running (PID $(cat "$PID_FILE")) on http://${HOST}:${PORT}/v1"
        curl -s "http://${HOST}:${PORT}/v1/models" || true
        echo ""
    else
        echo "vLLM is NOT running."
    fi
}

case "$ACTION" in
    stop)
        stop_server
        exit 0
        ;;
    status)
        status_server
        exit 0
        ;;
    logs)
        tail -n 100 -f "$LOG_FILE"
        exit 0
        ;;
    start)
        ;;
    *)
        echo "Usage: $0 [start|stop|status|logs]"
        exit 1
        ;;
esac

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "vLLM is already running (PID $(cat "$PID_FILE")). Run '$0 stop' first."
    exit 0
fi

if [[ ! -x "$VLLM_BIN" ]]; then
    echo "Error: vLLM binary not found at $VLLM_BIN"
    exit 1
fi

EXTRA_ARGS=()
if [[ "$SERVED_NAME" == *"qwen3"* || "$MODEL_PATH" == *"Qwen3"* ]]; then
    EXTRA_ARGS+=(--language-model-only --reasoning-parser "$REASONING_PARSER")
fi

echo "Starting vLLM..."
echo "  Model:  $MODEL_PATH"
echo "  Name:   $SERVED_NAME"
echo "  Listen: http://${HOST}:${PORT}/v1"
echo "  Log:    $LOG_FILE"

nohup "$VLLM_BIN" serve "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_CALL_PARSER" \
    --enforce-eager \
    "${EXTRA_ARGS[@]}" \
    > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Launched in background (PID $(cat "$PID_FILE")). Waiting for /v1/models..."

for _ in $(seq 1 90); do
    if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "vLLM is READY at http://${HOST}:${PORT}/v1 (model: $SERVED_NAME)"
        exit 0
    fi
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "vLLM exited unexpectedly. Last 40 lines of log:"
        tail -n 40 "$LOG_FILE"
        exit 1
    fi
    sleep 2
done

echo "Timed out waiting for vLLM. Check logs with: bash scripts/start_vllm_agent.sh logs"
exit 1
