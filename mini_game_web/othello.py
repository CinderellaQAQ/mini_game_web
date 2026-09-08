from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from othello.config import (
    BLACK,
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


OTHELLO_DIFFICULTIES: dict[str, dict[str, Any]] = {
    "easy": {"label": "简单电脑", "sims": 100},
    "hard": {"label": "困难电脑", "sims": 200},
    "unbeatable": {"label": "无敌电脑", "sims": 400},
}
OTHELLO_DEFAULT_DIFFICULTY = "hard"


class OthelloGameCreate(BaseModel):
    mode: str = Field(default=MODE_HUMAN_BLACK)
    difficulty: str = Field(default=OTHELLO_DEFAULT_DIFFICULTY)


class OthelloMoveRequest(BaseModel):
    row: int | None = None
    col: int | None = None
    action: int | None = None


@dataclass
class OthelloSession:
    mode: str
    difficulty: str = OTHELLO_DEFAULT_DIFFICULTY
    sims: int = OTHELLO_DIFFICULTIES[OTHELLO_DEFAULT_DIFFICULTY]["sims"]
    state: OthelloState = field(default_factory=OthelloState.initial)
    history: list[dict[str, Any]] = field(default_factory=list)
    last_move: dict[str, Any] | None = None


def human_player_for_mode(mode: str) -> int | None:
    if mode == MODE_HUMAN_BLACK:
        return BLACK
    if mode == MODE_HUMAN_WHITE:
        return WHITE
    return None


def session_response(session_id: str, session: OthelloSession) -> dict[str, Any]:
    state = session.state
    black, white = state.counts()
    winner = state.winner() if state.is_terminal() else None
    return {
        "session_id": session_id,
        "mode": session.mode,
        "difficulty": session.difficulty,
        "difficulty_label": OTHELLO_DIFFICULTIES[session.difficulty]["label"],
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


def create_othello_router(
    model_path: str | Path,
    device: str = "cpu",
) -> APIRouter:
    device_t = torch.device(device)
    model, model_payload = load_inference_model(model_path, device=device_t)
    sessions: dict[str, OthelloSession] = {}
    router = APIRouter(tags=["othello"])

    def choose_ai_action(state: OthelloState, num_simulations: int) -> int:
        legal = state.legal_actions()
        if not legal:
            raise HTTPException(status_code=409, detail="game is already finished")
        if legal == [PASS_ACTION]:
            return PASS_ACTION
        mcts = MCTS(
            model=model,
            device=device_t,
            num_simulations=num_simulations,
            dirichlet_epsilon=0.0,
        )
        action, _ = mcts.select_action(
            state,
            temperature=0.0,
            add_dirichlet_noise=False,
        )
        return int(action)

    def move_payload(
        state: OthelloState,
        actor: str,
        player: int,
        action: int,
    ) -> dict[str, Any]:
        player_name = PLAYER_NAMES[player]
        if action == PASS_ACTION:
            return {
                "actor": actor,
                "player": player_name,
                "action": action,
                "pass": True,
                "flips": [],
            }

        row, col = action_to_rc(action)
        flips = [
            {"row": int(r), "col": int(c)}
            for r, c in _flips_for_action(state.board, player, action)
        ]
        return {
            "actor": actor,
            "player": player_name,
            "action": action,
            "row": row,
            "col": col,
            "flips": flips,
        }

    def apply_action(session: OthelloSession, actor: str, action: int) -> None:
        player = session.state.player
        move = move_payload(session.state, actor, player, action)
        session.state = session.state.apply(action)
        session.history.append(
            {key: value for key, value in move.items() if key != "flips"}
        )
        session.last_move = move

    def advance_to_human_or_done(session: OthelloSession) -> None:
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

    @router.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "game": "othello",
            "model": str(model_path),
            "device": str(device_t),
            "difficulties": OTHELLO_DIFFICULTIES,
            "default_difficulty": OTHELLO_DEFAULT_DIFFICULTY,
            "modes": list(SUPPORTED_MODES),
            "model_iteration": model_payload.get("iteration"),
        }

    @router.post("/api/games")
    def create_game(body: OthelloGameCreate) -> dict[str, Any]:
        if body.mode not in SUPPORTED_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported mode: {body.mode}",
            )
        if body.difficulty not in OTHELLO_DIFFICULTIES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported difficulty: {body.difficulty}",
            )
        session_id = uuid.uuid4().hex
        session = OthelloSession(
            mode=body.mode,
            difficulty=body.difficulty,
            sims=int(OTHELLO_DIFFICULTIES[body.difficulty]["sims"]),
        )
        sessions[session_id] = session
        return session_response(session_id, session)

    @router.get("/api/games/{session_id}")
    def get_game(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")
        return session_response(session_id, session)

    @router.post("/api/games/{session_id}/move")
    def human_move(
        session_id: str,
        body: OthelloMoveRequest,
    ) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")

        human = human_player_for_mode(session.mode)
        if human is None:
            raise HTTPException(
                status_code=400,
                detail="human moves are not used in ai_vs_ai mode",
            )
        if session.state.player != human:
            advance_to_human_or_done(session)
            if session.state.player != human:
                raise HTTPException(
                    status_code=409,
                    detail="it is not the human player's turn",
                )

        if body.action is not None:
            action = int(body.action)
        elif body.row is not None and body.col is not None:
            action = rc_to_action(int(body.row), int(body.col))
        else:
            raise HTTPException(
                status_code=400,
                detail="provide either action or row and col",
            )

        apply_action(session, "human", action)
        return session_response(session_id, session)

    @router.post("/api/games/{session_id}/step")
    def ai_step(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown session")
        if session.state.is_terminal():
            return session_response(session_id, session)
        legal = session.state.legal_actions()
        if legal == [PASS_ACTION]:
            apply_action(session, "auto", PASS_ACTION)
        else:
            apply_action(session, "ai", choose_ai_action(session.state, session.sims))
        return session_response(session_id, session)

    @router.delete("/api/games/{session_id}")
    def delete_game(session_id: str) -> dict[str, Any]:
        existed = sessions.pop(session_id, None) is not None
        return {"deleted": existed}

    return router
