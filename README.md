# Mini Game Web

Browser WebUI service for a small game collection. The current game is Othello.

This project owns only the WebUI, API service, launch script, and deployment examples. Othello rules, MCTS, and model loading remain in the separate training project.

## Relationship

```text
/code/othello        -> training, evaluation, rules, MCTS, neural network, model files
/code/mini_game_web  -> browser UI, FastAPI service, deployment files
```

`mini_game_web` imports the `othello` Python package through `OTHELLO_PROJECT` / `PYTHONPATH`.

## Install

```bash
cd /code/mini_game_web

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

The Othello training project must also be available, normally at `/code/othello`.

## Start

```bash
cd /code/mini_game_web

OTHELLO_PROJECT=/code/othello \
MODEL=/code/othello/runs/othello_pro_v1/models/iter_0030.pt \
DEVICE=cuda \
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

PYTHONPATH=/code/othello \
python -m mini_game_web.server \
  --model /code/othello/runs/othello_pro_v1/models/iter_0030.pt \
  --device cuda \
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

## Deployment Examples

```text
deploy/mini-game-web.service
deploy/nginx.conf.example
```
