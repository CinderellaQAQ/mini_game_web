#!/usr/bin/env bash
set -euo pipefail

OTHELLO_PROJECT="${OTHELLO_PROJECT:-/code/othello}"
MODEL="${MODEL:-$OTHELLO_PROJECT/runs/othello_pro_v1/models/final.pt}"
DEVICE="${DEVICE:-cuda}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

export PYTHONPATH="$OTHELLO_PROJECT:${PYTHONPATH:-}"

python -m mini_game_web.server \
  --model "$MODEL" \
  --device "$DEVICE" \
  --host "$HOST" \
  --port "$PORT"
