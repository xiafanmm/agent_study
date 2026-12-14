#!/usr/bin/env bash
# One-click dev-machine environment setup for agent_study (kml-dtmachine-19445-prod).
# Creates .env pointing to local vLLM (127.0.0.1:18080/v1) and syncs uv dependencies.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

# Prefer system uv; fall back to the conda env's uv on kml-dtmachine-19445-prod
UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" && -x "/locallife_ikki/merchant_data/live_subtitle_demo/envs/qwen35/bin/uv" ]]; then
    UV_BIN="/locallife_ikki/merchant_data/live_subtitle_demo/envs/qwen35/bin/uv"
fi

if [[ ! -f "$REPO_DIR/.env" ]]; then
    cat > "$REPO_DIR/.env" <<'EOF'
# Dev Machine Local vLLM Endpoint (started by scripts/start_vllm_agent.sh)
MAGPIE_BASE_URL=http://127.0.0.1:18080/v1
MAGPIE_API_KEY=EMPTY
TEACHER_MODEL=qwen3.5-9b

# Stage 2: Student Model (switch MODEL_PATH & SERVED_NAME when running student)
STUDENT_BASE_URL=http://127.0.0.1:18080/v1
STUDENT_API_KEY=EMPTY
STUDENT_MODEL=qwen2.5-3b

# Stage 3 & 4: HuggingFace & WandB (optional)
HF_TOKEN=
WANDB_API_KEY=
EOF
    echo "Created $REPO_DIR/.env for local vLLM (127.0.0.1:18080/v1)."
else
    echo "$REPO_DIR/.env already exists; keeping existing file."
fi

if [[ -n "$UV_BIN" ]]; then
    echo "Syncing lightweight dependencies with $UV_BIN..."
    "$UV_BIN" sync
else
    echo "Warning: uv not found in PATH or /locallife_ikki/merchant_data/live_subtitle_demo/envs/qwen35/bin/uv."
    echo "Install uv or run 'uv sync' manually."
fi

echo "Setup complete! Next steps:"
echo "  1. Start vLLM (Qwen3.5-9B):  bash scripts/start_vllm_agent.sh"
echo "  2. Run Stage 1 smoke test:   uv run python 01_react_loop/main.py"
echo "  3. Stop vLLM when done:      bash scripts/start_vllm_agent.sh stop"
