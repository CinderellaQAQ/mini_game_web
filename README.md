# Mini Game Web

Browser WebUI service for a small game collection. It currently includes Othello, two-player Da Vinci Code, and a human-versus-player-AI Tetris race.

This project owns only the WebUI, API service, launch script, and deployment examples. Game rules, search/training code, and model loading remain in their separate training projects.

## Relationship

```text
/code/othello        -> training, evaluation, rules, MCTS, neural network, model files
/code/DaVinciCode    -> Da Vinci Code rules, baselines, PPO policy, model files
/code/Tetris         -> Tetris SRS engine, player/dealer agents, model files
/code/mini_game_web  -> browser UI, FastAPI service, deployment files
```

`mini_game_web` imports the three training projects through `OTHELLO_PROJECT`, `DAVINCI_PROJECT`, `TETRIS_PROJECT`, and `PYTHONPATH`.

## Project Structure

```text
mini_game_web/
  server.py             -> shared application assembly and startup only
  othello.py            -> Othello sessions, MCTS and API routes
  davinci.py            -> Da Vinci Code rules adapter, models and API routes
  tetris.py             -> synchronized Tetris race, piece sources and API routes
  static/
    index.html          -> shared page structure
    main.js             -> shared navigation and HTTP client
    othello.js          -> Othello browser interaction
    davinci.js          -> Da Vinci Code browser interaction
    tetris.js           -> parallel Tetris boards and controls
```

The public URLs and API paths stay unchanged. Each game owns its own state, routes, model loading, and browser-side interaction code; `server.py` only assembles them into one service.

## Install

```bash
cd /code/mini_game_web

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

All three training projects must be available, normally at `/code/othello`, `/code/DaVinciCode`, and `/code/Tetris`.

## Start

```bash
cd /code/mini_game_web

OTHELLO_PROJECT=/code/othello \
DAVINCI_PROJECT=/code/DaVinciCode \
TETRIS_PROJECT=/code/Tetris \
OTHELLO_MODEL=/code/othello/runs/othello_pro_v1/models/iter_0030.pt \
OTHELLO_DEVICE=cuda \
DAVINCI_EASY_MODEL="" \
DAVINCI_HARD_MODEL="" \
DAVINCI_DEVICE=cpu \
TETRIS_PLAYER_MODEL=/code/Tetris/runs/player_ai_v1/best.pt \
TETRIS_DEALER_BAG_MODEL="" \
TETRIS_DEALER_UNRESTRICTED_MODEL="" \
TETRIS_DEVICE=cpu \
HOST=0.0.0.0 \
PORT=8000 \
bash scripts/serve_web.sh
```

If those values match your machine, this shorter command is enough:

```bash
cd /code/mini_game_web
bash scripts/serve_web.sh
```

Open:

```text
http://SERVER_IP:8000
```

## Direct Command

```bash
cd /code/mini_game_web

PYTHONPATH=/code/othello:/code/DaVinciCode:/code/Tetris \
python -m mini_game_web.server \
  --othello-model /code/othello/runs/othello_pro_v1/models/iter_0030.pt \
  --othello-device cuda \
  --davinci-easy-model "" \
  --davinci-hard-model "" \
  --davinci-device cpu \
  --tetris-player-model /code/Tetris/runs/player_ai_v1/best.pt \
  --tetris-dealer-bag-model "" \
  --tetris-dealer-unrestricted-model "" \
  --tetris-device cpu \
  --host 0.0.0.0 \
  --port 8000
```

## API

```text
GET    /api/health
GET    /api/info
POST   /api/games
GET    /api/games/{session_id}
POST   /api/games/{session_id}/move
POST   /api/games/{session_id}/step
DELETE /api/games/{session_id}

GET    /api/davinci/info
POST   /api/davinci/games
GET    /api/davinci/games/{session_id}
POST   /api/davinci/games/{session_id}/action
DELETE /api/davinci/games/{session_id}

GET    /api/tetris/info
POST   /api/tetris/games
GET    /api/tetris/games/{session_id}
POST   /api/tetris/games/{session_id}/human/place
POST   /api/tetris/games/{session_id}/computer/place
DELETE /api/tetris/games/{session_id}
```

Create a game:

```http
POST /api/games
Content-Type: application/json

{"mode": "human_black", "difficulty": "hard"}
```

Available difficulties:

```text
easy        100 simulations
hard        200 simulations
unbeatable  400 simulations
```

Create a Da Vinci Code game:

```http
POST /api/davinci/games
Content-Type: application/json

{"difficulty": "hard"}
```

By default, both Da Vinci Code difficulties use information-safe heuristic agents. `easy` uses a conservative continuation threshold of `0.80`, while `hard` uses a more aggressive threshold of `0.65`. Supplying `DAVINCI_EASY_MODEL` or `DAVINCI_HARD_MODEL` still overrides that difficulty with a trained policy model.

Create a Tetris race:

```http
POST /api/tetris/games
Content-Type: application/json

{"difficulty": "bag"}
```

Tetris provides four modes: `bag` (standard 7-bag), `random` (IID random), `dealer_ai_bag` (AI selects only from pieces remaining in the current 7-bag), and `dealer_ai_unrestricted` (AI may select any of the seven pieces on every turn). The human and computer use identical rules and a 10,000-piece limit, while their piece sources are independently seeded and produce separate current/preview sequences. Configure the two AI modes independently with `TETRIS_DEALER_BAG_MODEL` and `TETRIS_DEALER_UNRESTRICTED_MODEL`. Until those checkpoints are provided, the UI marks them as pending and falls back to standard 7-bag and IID random respectively. The computer player uses `TETRIS_PLAYER_MODEL`; if it is empty or missing, the service falls back to the training project's deterministic heuristic player.

Both active pieces visibly fall one row per timer tick, but the human and computer use fully independent timers and lock immediately on reaching their own landing position. The human interval is 1.0 seconds for pieces 1–2,000, 0.8 seconds for 2,001–4,000, 0.6 seconds for 4,001–6,000, 0.4 seconds for 6,001–8,000, and 0.2 seconds for 8,001–10,000. The computer runs at four times that speed: 0.25, 0.20, 0.15, 0.10, and 0.05 seconds per row over the same ranges. Arrow Down soft-drops only the human piece by one row; Arrow Up or `D` rotates clockwise, `A` rotates counterclockwise, and Space hard-drops.

## Deployment Examples

```text
deploy/mini-game-web.service
deploy/nginx.conf.example
```
