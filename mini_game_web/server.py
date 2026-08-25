from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from othello.config import (
    BLACK,
    MODE_AI_VS_AI,
    MODE_HUMAN_BLACK,
    MODE_HUMAN_WHITE,
    PASS_ACTION,
    PLAYER_NAMES,
    SUPPORTED_MODES,
    WHITE,
)
from othello.game import OthelloState, _flips_for_action, action_to_rc, rc_to_action
from othello.mcts import MCTS
from othello.network import load_inference_model


DIFFICULTIES: dict[str, dict[str, Any]] = {
    "easy": {"label": "简单电脑", "sims": 100},
    "hard": {"label": "困难电脑", "sims": 200},
    "unbeatable": {"label": "无敌电脑", "sims": 400},
}
DEFAULT_DIFFICULTY = "hard"


class GameCreate(BaseModel):
    mode: str = Field(default=MODE_HUMAN_BLACK)
    difficulty: str = Field(default=DEFAULT_DIFFICULTY)


class MoveRequest(BaseModel):
    row: int | None = None
    col: int | None = None
    action: int | None = None


@dataclass
class GameSession:
    mode: str
    difficulty: str = DEFAULT_DIFFICULTY
    sims: int = DIFFICULTIES[DEFAULT_DIFFICULTY]["sims"]
    state: OthelloState = field(default_factory=OthelloState.initial)
    history: list[dict[str, Any]] = field(default_factory=list)
    last_move: dict[str, Any] | None = None


def human_player_for_mode(mode: str) -> int | None:
    if mode == MODE_HUMAN_BLACK:
        return BLACK
    if mode == MODE_HUMAN_WHITE:
        return WHITE
    return None


def response_for_session(session_id: str, session: GameSession) -> dict[str, Any]:
    state = session.state
    black, white = state.counts()
    winner = state.winner() if state.is_terminal() else None
    return {
        "session_id": session_id,
        "mode": session.mode,
        "difficulty": session.difficulty,
        "difficulty_label": DIFFICULTIES[session.difficulty]["label"],
        "sims": session.sims,
        "board": state.to_response_board(),
        "player": state.player_name(),
        "legal": state.legal_actions(),
        "black": black,
        "white": white,
        "terminal": state.is_terminal(),
        "winner": None if winner is None else PLAYER_NAMES.get(winner, "draw"),
        "move_number": state.move_number,
        "history": session.history[-8:],
        "last_move": session.last_move,
    }


def create_app(model_path: str | Path, device: str = "cpu") -> FastAPI:
    device_t = torch.device(device)
    model, payload = load_inference_model(model_path, device=device_t)
    sessions: dict[str, GameSession] = {}
    static_dir = Path(__file__).with_name("static")

    def choose_ai_action(state: OthelloState, num_simulations: int) -> int:
        legal = state.legal_actions()
        if not legal:
            raise HTTPException(status_code=409, detail="game is already finished")
        if legal == [PASS_ACTION]:
            return PASS_ACTION
        mcts = MCTS(model=model, device=device_t, num_simulations=num_simulations, dirichlet_epsilon=0.0)
        action, _ = mcts.select_action(state, temperature=0.0, add_dirichlet_noise=False)
        return int(action)

    def move_payload(state: OthelloState, actor: str, player: int, action: int) -> dict[str, Any]:
        player_name = PLAYER_NAMES[player]
        if action == PASS_ACTION:
            return {"actor": actor, "player": player_name, "action": action, "pass": True, "flips": []}

        row, col = action_to_rc(action)
        flips = [{"row": int(r), "col": int(c)} for r, c in _flips_for_action(state.board, player, action)]
        return {
            "actor": actor,
            "player": player_name,
            "action": action,
            "row": row,
            "col": col,
            "flips": flips,
        }

    def append_history(session: GameSession, move: dict[str, Any]) -> None:
        session.history.append({key: value for key, value in move.items() if key != "flips"})

    def apply_action(session: GameSession, actor: str, action: int) -> None:
        player = session.state.player
        move = move_payload(session.state, actor, player, action)
        session.state = session.state.apply(action)
        append_history(session, move)
        session.last_move = move

    def advance_to_human_or_done(session: GameSession) -> None:
        human = human_player_for_mode(session.mode)
        if human is None:
            return

        while not session.state.is_terminal():
            legal = session.state.legal_actions()
            if legal == [PASS_ACTION]:
                apply_action(session, "auto", PASS_ACTION)
                continue
            if session.state.player == human:
                return
            apply_action(session, "ai", choose_ai_action(session.state, session.sims))

    app = FastAPI(title="Mini Game Web", version="0.1.0")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "game": "othello",
            "model": str(model_path),
            "device": str(device_t),
            "difficulties": DIFFICULTIES,
            "default_difficulty": DEFAULT_DIFFICULTY,
            "modes": list(SUPPORTED_MODES),
            "model_iteration": payload.get("iteration"),
        }

    @app.post("/api/games")
    def create_game(body: GameCreate) -> dict[str, Any]:
        if body.mode not in SUPPORTED_MODES:
            raise HTTPException(status_code=400, detail=f"unsupported mode: {body.mode}")
        if body.difficulty not in DIFFICULTIES:
            raise HTTPException(status_code=400, detail=f"unsupported difficulty: {body.difficulty}")
        session_id = uuid.uuid4().hex
        session = GameSession(
            mode=body.mode,
            difficulty=body.difficulty,
            sims=int(DIFFICULTIES[body.difficulty]["sims"]),
        )
        sessions[session_id] = session
        return response_for_session(session_id, session)

    @app.get("/api/games/{session_id}")
    def get_game(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")
        return response_for_session(session_id, session)

    @app.post("/api/games/{session_id}/move")
    def human_move(session_id: str, body: MoveRequest) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")

        human = human_player_for_mode(session.mode)
        if human is None:
            raise HTTPException(status_code=400, detail="human moves are not used in ai_vs_ai mode")
        if session.state.player != human:
            advance_to_human_or_done(session)
            if session.state.player != human:
                raise HTTPException(status_code=409, detail="it is not the human player's turn")

        if body.action is not None:
            action = int(body.action)
        elif body.row is not None and body.col is not None:
            action = rc_to_action(int(body.row), int(body.col))
        else:
            raise HTTPException(status_code=400, detail="provide either action or row and col")

        apply_action(session, "human", action)
        return response_for_session(session_id, session)

    @app.post("/api/games/{session_id}/step")
    def ai_step(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")
        if session.state.is_terminal():
            return response_for_session(session_id, session)
        legal = session.state.legal_actions()
        if legal == [PASS_ACTION]:
            apply_action(session, "auto", PASS_ACTION)
        else:
            apply_action(session, "ai", choose_ai_action(session.state, session.sims))
        return response_for_session(session_id, session)

    @app.delete("/api/games/{session_id}")
    def delete_game(session_id: str) -> dict[str, Any]:
        existed = sessions.pop(session_id, None) is not None
        return {"deleted": existed}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the Othello WebUI with a trained model.")
    parser.add_argument("--model", required=True, help="Path to models/final.pt or another exported inference model.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(model_path=args.model, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
