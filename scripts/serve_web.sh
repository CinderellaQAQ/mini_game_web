#!/usr/bin/env bash
set -euo pipefail

OTHELLO_PROJECT="${OTHELLO_PROJECT:-/code/othello}"
DAVINCI_PROJECT="${DAVINCI_PROJECT:-/code/DaVinciCode}"
TETRIS_PROJECT="${TETRIS_PROJECT:-/code/Tetris}"
OTHELLO_MODEL="${OTHELLO_MODEL:-$OTHELLO_PROJECT/runs/othello_pro_v1/models/final.pt}"
OTHELLO_DEVICE="${OTHELLO_DEVICE:-cuda}"
DAVINCI_EASY_MODEL="${DAVINCI_EASY_MODEL:-}"
DAVINCI_HARD_MODEL="${DAVINCI_HARD_MODEL:-}"
DAVINCI_DEVICE="${DAVINCI_DEVICE:-cpu}"
TETRIS_PLAYER_MODEL="${TETRIS_PLAYER_MODEL:-$TETRIS_PROJECT/runs/player_ai_v1/best.pt}"
TETRIS_DEALER_BAG_MODEL="${TETRIS_DEALER_BAG_MODEL:-${TETRIS_DEALER_MODEL:-$TETRIS_PROJECT/runs/dealer_ai_7bag_v1/best.pt}}"
TETRIS_DEALER_UNRESTRICTED_MODEL="${TETRIS_DEALER_UNRESTRICTED_MODEL:-$TETRIS_PROJECT/runs/dealer_ai_unrestricted_v1/best.pt}"
TETRIS_DEVICE="${TETRIS_DEVICE:-cpu}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

export DAVINCI_PROJECT
export TETRIS_PROJECT
export PYTHONPATH="$OTHELLO_PROJECT:$DAVINCI_PROJECT:$TETRIS_PROJECT:${PYTHONPATH:-}"

python -m mini_game_web.server \
  --othello-model "$OTHELLO_MODEL" \
  --othello-device "$OTHELLO_DEVICE" \
  --davinci-easy-model "$DAVINCI_EASY_MODEL" \
  --davinci-hard-model "$DAVINCI_HARD_MODEL" \
  --davinci-device "$DAVINCI_DEVICE" \
  --tetris-player-model "$TETRIS_PLAYER_MODEL" \
  --tetris-dealer-bag-model "$TETRIS_DEALER_BAG_MODEL" \
  --tetris-dealer-unrestricted-model "$TETRIS_DEALER_UNRESTRICTED_MODEL" \
  --tetris-device "$TETRIS_DEVICE" \
  --host "$HOST" \
  --port "$PORT"
