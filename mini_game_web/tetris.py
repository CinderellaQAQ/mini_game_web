from __future__ import annotations

import os
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


TETRIS_PROJECT = Path(os.environ.get("TETRIS_PROJECT", "/code/Tetris"))
if str(TETRIS_PROJECT) not in sys.path:
    sys.path.insert(0, str(TETRIS_PROJECT))

from tetris_ai.agents import (  # noqa: E402
    DealerAgent,
    PlayerAgent,
    player_observation,
)
from tetris_ai.domain import (  # noqa: E402
    HIDDEN_ROWS,
    DealerObservation,
    Piece,
    PlacementCandidate,
)
from tetris_ai.engine import TetrisEngine  # noqa: E402
from tetris_ai.heuristic import HeuristicPlayer  # noqa: E402
from tetris_ai.pieces import cells  # noqa: E402
from tetris_ai.sources import (  # noqa: E402
    AdversarialBag,
    BagPieceSource,
    IIDPieceSource,
    PieceSource,
)


TETRIS_DIFFICULTIES: dict[str, dict[str, str]] = {
    "bag": {
        "label": "标准 7-bag 发牌",
        "short_label": "标准 7-bag",
        "description": "每袋七种方块各出现一次，最接近现代标准规则",
    },
    "random": {
        "label": "纯随机发牌",
        "short_label": "纯随机",
        "description": "七种方块独立随机，可能连续出现相同方块",
    },
    "dealer_ai_bag": {
        "label": "AI发牌（7-bag规则）",
        "short_label": "AI发牌（7-bag）",
        "description": "AI 只能从当前袋内剩余方块中选择；模型待接入时使用标准 7-bag",
    },
    "dealer_ai_unrestricted": {
        "label": "最别扭AI发牌（无限制）",
        "short_label": "最别扭AI发牌",
        "description": "AI 可在每一步选择任意方块；模型待接入时使用纯随机发牌",
    },
}
TETRIS_DEFAULT_DIFFICULTY = "bag"
PIECE_NAMES = {piece: piece.name for piece in Piece}


@dataclass(slots=True)
class TetrisModels:
    player: PlayerAgent | HeuristicPlayer
    player_path: str | None
    player_engine: str
    player_label: str
    dealer_bag: DealerAgent | None
    dealer_bag_path: str | None
    dealer_unrestricted: DealerAgent | None
    dealer_unrestricted_path: str | None


@dataclass(slots=True)
class TetrisSession:
    difficulty: str
    human: TetrisEngine
    computer: TetrisEngine
    human_source: PieceSource
    computer_source: PieceSource
    models: TetrisModels
    seed: int
    human_dealer_bag: AdversarialBag | None = None
    computer_dealer_bag: AdversarialBag | None = None
    last_round: dict[str, Any] | None = None
    terminal: bool = False
    winner: str | None = None
    max_pieces: int = 10_000
    human_piece_history: list[str] = field(default_factory=list)
    computer_piece_history: list[str] = field(default_factory=list)
    computer_candidate_index: int | None = None
    revision: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def _optional_path(raw_path: str | Path | None) -> str | None:
    value = str(raw_path).strip() if raw_path else ""
    return value or None


def load_tetris_models(
    player_model: str | Path | None,
    dealer_bag_model: str | Path | None,
    dealer_unrestricted_model: str | Path | None,
    device: str,
) -> TetrisModels:
    player_path = _optional_path(player_model)
    dealer_bag_path = _optional_path(dealer_bag_model)
    dealer_unrestricted_path = _optional_path(dealer_unrestricted_model)

    if player_path and Path(player_path).is_file():
        player: PlayerAgent | HeuristicPlayer = PlayerAgent.from_checkpoint(
            player_path, device=device
        )
        player_engine = "policy"
        player_label = "强化学习玩家 AI"
    else:
        player = HeuristicPlayer()
        player_engine = "heuristic"
        player_label = (
            f"启发式玩家（未找到 {Path(player_path).name}）"
            if player_path
            else "启发式玩家（模型待接入）"
        )
        player_path = None

    dealer_bag = None
    if dealer_bag_path and Path(dealer_bag_path).is_file():
        dealer_bag = DealerAgent.from_checkpoint(dealer_bag_path, device=device)
    else:
        dealer_bag_path = None

    dealer_unrestricted = None
    if dealer_unrestricted_path and Path(dealer_unrestricted_path).is_file():
        dealer_unrestricted = DealerAgent.from_checkpoint(
            dealer_unrestricted_path,
            device=device,
        )
    else:
        dealer_unrestricted_path = None

    return TetrisModels(
        player=player,
        player_path=player_path,
        player_engine=player_engine,
        player_label=player_label,
        dealer_bag=dealer_bag,
        dealer_bag_path=dealer_bag_path,
        dealer_unrestricted=dealer_unrestricted,
        dealer_unrestricted_path=dealer_unrestricted_path,
    )


def _dealer_observation(
    engine: TetrisEngine,
    action_mask: np.ndarray,
) -> DealerObservation:
    if engine.current_piece is None:
        raise RuntimeError("dealer AI requires a current piece")
    return DealerObservation(
        board=engine.board.copy(),
        current_piece=engine.current_piece,
        combo=engine.combo,
        back_to_back=engine.back_to_back,
        bag_mask=action_mask.copy(),
    )


def _next_piece(session: TetrisSession, side: str) -> Piece:
    if side == "human":
        engine = session.human
        source = session.human_source
        dealer_bag = session.human_dealer_bag
    elif side == "computer":
        engine = session.computer
        source = session.computer_source
        dealer_bag = session.computer_dealer_bag
    else:
        raise ValueError(f"unknown Tetris side: {side}")

    if session.difficulty == "dealer_ai_bag" and session.models.dealer_bag is not None:
        if dealer_bag is None:
            raise RuntimeError("dealer bag is not initialized")
        piece = session.models.dealer_bag.choose_next(
            _dealer_observation(engine, dealer_bag.mask), deterministic=True
        )
        return dealer_bag.take(piece)
    if (
        session.difficulty == "dealer_ai_unrestricted"
        and session.models.dealer_unrestricted is not None
    ):
        return session.models.dealer_unrestricted.choose_next(
            _dealer_observation(engine, np.ones(len(Piece), dtype=np.bool_)),
            deterministic=True,
        )
    return source.next_piece()


def new_tetris_session(
    difficulty: str,
    models: TetrisModels,
    *,
    seed: int,
) -> TetrisSession:
    source_type = (
        IIDPieceSource
        if difficulty in {"random", "dealer_ai_unrestricted"}
        else BagPieceSource
    )
    human_source: PieceSource = source_type(seed ^ 0x48554D41)
    computer_source: PieceSource = source_type(seed ^ 0x434F4D50)

    human_current = human_source.next_piece()
    computer_current = computer_source.next_piece()
    human = TetrisEngine()
    computer = TetrisEngine()
    human.reset(human_current, None)
    computer.reset(computer_current, None)

    human_dealer_bag = None
    computer_dealer_bag = None
    if difficulty == "dealer_ai_bag" and models.dealer_bag is not None:
        human_dealer_bag = AdversarialBag()
        computer_dealer_bag = AdversarialBag()
        human_dealer_bag.take(human_current)
        computer_dealer_bag.take(computer_current)

    session = TetrisSession(
        difficulty=difficulty,
        human=human,
        computer=computer,
        human_source=human_source,
        computer_source=computer_source,
        models=models,
        seed=seed,
        human_dealer_bag=human_dealer_bag,
        computer_dealer_bag=computer_dealer_bag,
        human_piece_history=[PIECE_NAMES[human_current]],
        computer_piece_history=[PIECE_NAMES[computer_current]],
    )
    human_next_piece = _next_piece(session, "human")
    computer_next_piece = _next_piece(session, "computer")
    human.set_next_piece(human_next_piece)
    computer.set_next_piece(computer_next_piece)
    session.human_piece_history.append(PIECE_NAMES[human_next_piece])
    session.computer_piece_history.append(PIECE_NAMES[computer_next_piece])
    computer_candidates = computer.enumerate_placements()
    if computer_candidates:
        session.computer_candidate_index = _choose_computer_candidate(
            session,
            computer_candidates,
        )
    return session


def _choose_computer_candidate(
    session: TetrisSession,
    candidates: list[PlacementCandidate],
) -> int:
    player = session.models.player
    if isinstance(player, PlayerAgent):
        return player.act(
            observation=player_observation(session.computer),
            candidates=candidates,
            deterministic=True,
        ).candidate_index
    return player.act(candidates)


def _step_summary(
    candidate: PlacementCandidate,
    result: Any,
    piece: Piece,
) -> dict[str, Any]:
    spin_labels = {"none": "", "mini": "T-Spin Mini", "full": "T-Spin"}
    return {
        "piece": PIECE_NAMES[piece],
        "score_delta": int(result.score_delta),
        "lines_cleared": int(result.lines_cleared),
        "spin": result.spin,
        "spin_label": spin_labels[result.spin],
        "x": int(candidate.placement.x),
        "rotation": int(candidate.placement.rotation),
        "path": list(candidate.placement.path),
    }


def _lane_finished(engine: TetrisEngine, max_pieces: int) -> bool:
    return engine.game_over or engine.pieces_placed >= max_pieces


def _update_match_result(session: TetrisSession) -> None:
    human = session.human
    computer = session.computer
    human_finished = _lane_finished(human, session.max_pieces)
    computer_finished = _lane_finished(computer, session.max_pieces)
    session.terminal = human_finished and computer_finished
    if not session.terminal:
        session.winner = None
        return
    human_key = (human.pieces_placed, human.total_lines, human.score)
    computer_key = (
        computer.pieces_placed,
        computer.total_lines,
        computer.score,
    )
    if human_key > computer_key:
        session.winner = "human"
    elif computer_key > human_key:
        session.winner = "computer"
    else:
        session.winner = "draw"


def place_human_candidate(session: TetrisSession, candidate_index: int) -> None:
    if _lane_finished(session.human, session.max_pieces):
        raise RuntimeError("the human Tetris game has already ended")

    human_candidates = session.human.enumerate_placements()
    if not 0 <= candidate_index < len(human_candidates):
        raise ValueError("selected placement is no longer available")

    human_candidate = human_candidates[candidate_index]
    human_piece = session.human.current_piece
    if human_piece is None:
        raise RuntimeError("human Tetris engine has no current piece")

    human_result = session.human.step(human_candidate.placement)
    session.last_round = {
        **(session.last_round or {}),
        "human": _step_summary(human_candidate, human_result, human_piece),
    }
    if not _lane_finished(session.human, session.max_pieces):
        human_next_piece = _next_piece(session, "human")
        session.human.set_next_piece(human_next_piece)
        session.human_piece_history.append(PIECE_NAMES[human_next_piece])
    session.revision += 1
    _update_match_result(session)


def place_computer_candidate(session: TetrisSession) -> None:
    if _lane_finished(session.computer, session.max_pieces):
        raise RuntimeError("the computer Tetris game has already ended")

    computer_candidates = session.computer.enumerate_placements()
    computer_index = session.computer_candidate_index
    if computer_index is None or not 0 <= computer_index < len(computer_candidates):
        if not computer_candidates:
            session.computer.game_over = True
            session.computer_candidate_index = None
            session.revision += 1
            _update_match_result(session)
            return
        computer_index = _choose_computer_candidate(session, computer_candidates)
    computer_candidate = computer_candidates[computer_index]
    computer_piece = session.computer.current_piece
    if computer_piece is None:
        raise RuntimeError("computer Tetris engine has no current piece")

    computer_result = session.computer.step(computer_candidate.placement)
    session.last_round = {
        **(session.last_round or {}),
        "computer": _step_summary(
            computer_candidate,
            computer_result,
            computer_piece,
        ),
    }
    if not _lane_finished(session.computer, session.max_pieces):
        computer_next_piece = _next_piece(session, "computer")
        session.computer.set_next_piece(computer_next_piece)
        session.computer_piece_history.append(PIECE_NAMES[computer_next_piece])

    computer_candidates = session.computer.enumerate_placements()
    session.computer_candidate_index = (
        _choose_computer_candidate(session, computer_candidates)
        if computer_candidates
        else None
    )
    session.revision += 1
    _update_match_result(session)


def _engine_response(
    engine: TetrisEngine,
    max_pieces: int,
    *,
    computer: bool = False,
) -> dict[str, Any]:
    finished = _lane_finished(engine, max_pieces)
    piece_number = int(engine.pieces_placed) + (0 if finished else 1)
    delay_ms = (
        _computer_fall_delay_ms(max(1, piece_number))
        if computer
        else _fall_delay_ms(max(1, piece_number))
    )
    return {
        "board": engine.visible_board().astype(int).tolist(),
        "score": int(engine.score),
        "lines": int(engine.total_lines),
        "combo": int(engine.combo),
        "back_to_back": bool(engine.back_to_back),
        "pieces": int(engine.pieces_placed),
        "game_over": bool(engine.game_over),
        "finished": finished,
        "piece_number": piece_number,
        "fall_delay_ms": delay_ms,
        "current_piece": (
            PIECE_NAMES[engine.current_piece]
            if engine.current_piece is not None
            else None
        ),
        "next_piece": (
            PIECE_NAMES[engine.next_piece]
            if engine.next_piece is not None
            else None
        ),
    }


def _candidate_response(
    index: int,
    candidate: PlacementCandidate,
    piece: Piece,
) -> dict[str, Any]:
    placement = candidate.placement
    projected_cells = [
        [placement.x + cell_x, placement.y + cell_y - HIDDEN_ROWS]
        for cell_x, cell_y in cells(piece, placement.rotation)
    ]
    return {
        "index": index,
        "x": int(placement.x),
        "y": int(placement.y - HIDDEN_ROWS),
        "rotation": int(placement.rotation),
        "spin": placement.spin,
        "cells": projected_cells,
        "path_length": len(placement.path),
        "lines_cleared": int(candidate.lines_cleared),
        "score_delta": int(candidate.score_delta),
    }


def _dealer_status(session: TetrisSession) -> tuple[str, str]:
    if session.difficulty == "bag":
        return "7bag", "标准 7-bag 发牌"
    if session.difficulty == "random":
        return "random", "纯随机发牌"
    if session.difficulty == "dealer_ai_bag":
        if session.models.dealer_bag is not None:
            return "policy", "AI发牌（7-bag规则）"
        return "fallback", "AI发牌模型待接入 · 当前使用独立标准 7-bag"
    if session.models.dealer_unrestricted is not None:
        return "policy", "最别扭AI发牌（无限制）"
    return "fallback", "最别扭发牌模型待接入 · 当前使用独立纯随机"


def _fall_delay_ms(piece_number: int) -> int:
    if piece_number <= 2_000:
        return 1_000
    if piece_number <= 4_000:
        return 800
    if piece_number <= 6_000:
        return 600
    if piece_number <= 8_000:
        return 400
    return 200


def _computer_fall_delay_ms(piece_number: int) -> int:
    return _fall_delay_ms(piece_number) // 4


def session_response(session_id: str, session: TetrisSession) -> dict[str, Any]:
    current = session.human.current_piece
    next_piece = session.human.next_piece
    candidates: list[dict[str, Any]] = []
    human_finished = _lane_finished(session.human, session.max_pieces)
    computer_finished = _lane_finished(session.computer, session.max_pieces)
    if not human_finished and current is not None:
        candidates = [
            _candidate_response(index, candidate, current)
            for index, candidate in enumerate(session.human.enumerate_placements())
        ]
    computer_target = None
    computer_current = session.computer.current_piece
    if (
        not computer_finished
        and computer_current is not None
        and session.computer_candidate_index is not None
    ):
        computer_candidates = session.computer.enumerate_placements()
        if 0 <= session.computer_candidate_index < len(computer_candidates):
            computer_target = _candidate_response(
                session.computer_candidate_index,
                computer_candidates[session.computer_candidate_index],
                computer_current,
            )
    dealer_engine, dealer_label = _dealer_status(session)
    round_number = int(session.human.pieces_placed) + (0 if human_finished else 1)
    return {
        "session_id": session_id,
        "difficulty": session.difficulty,
        "difficulty_label": TETRIS_DIFFICULTIES[session.difficulty]["label"],
        "dealer_engine": dealer_engine,
        "dealer_label": dealer_label,
        "player_engine": session.models.player_engine,
        "player_label": session.models.player_label,
        "current_piece": PIECE_NAMES[current] if current is not None else None,
        "next_piece": PIECE_NAMES[next_piece] if next_piece is not None else None,
        "round": round_number,
        "fall_delay_ms": _fall_delay_ms(max(1, round_number)),
        "human": _engine_response(session.human, session.max_pieces),
        "computer": _engine_response(
            session.computer,
            session.max_pieces,
            computer=True,
        ),
        "candidates": candidates,
        "computer_target": computer_target,
        "last_round": session.last_round,
        "terminal": session.terminal,
        "winner": session.winner,
        "revision": session.revision,
        "max_pieces": session.max_pieces,
        "recent_pieces": {
            "human": session.human_piece_history[-12:],
            "computer": session.computer_piece_history[-12:],
        },
    }


class TetrisGameCreate(BaseModel):
    difficulty: str = Field(default=TETRIS_DEFAULT_DIFFICULTY)


class TetrisPlacementRequest(BaseModel):
    candidate_index: int = Field(ge=0)


def create_tetris_router(
    player_model: str | Path | None,
    dealer_bag_model: str | Path | None,
    dealer_unrestricted_model: str | Path | None,
    device: str = "cpu",
) -> APIRouter:
    models = load_tetris_models(
        player_model,
        dealer_bag_model,
        dealer_unrestricted_model,
        device,
    )
    sessions: dict[str, TetrisSession] = {}
    router = APIRouter(prefix="/api/tetris", tags=["tetris"])

    @router.get("/info")
    def info() -> dict[str, Any]:
        dealer_availability = {
            "dealer_ai_bag": models.dealer_bag is not None,
            "dealer_ai_unrestricted": models.dealer_unrestricted is not None,
        }
        difficulties = {
            key: {
                **value,
                "engine": (
                    "policy"
                    if dealer_availability.get(key)
                    else "fallback"
                    if key in dealer_availability
                    else key
                ),
            }
            for key, value in TETRIS_DIFFICULTIES.items()
        }
        return {
            "game": "tetris",
            "device": device,
            "default_difficulty": TETRIS_DEFAULT_DIFFICULTY,
            "difficulties": difficulties,
            "player_engine": models.player_engine,
            "player_label": models.player_label,
            "player_model_path": models.player_path,
            "dealer_bag_model_path": models.dealer_bag_path,
            "dealer_unrestricted_model_path": models.dealer_unrestricted_path,
        }

    @router.post("/games")
    def create_game(body: TetrisGameCreate) -> dict[str, Any]:
        if body.difficulty not in TETRIS_DIFFICULTIES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported Tetris difficulty: {body.difficulty}",
            )
        session_id = uuid.uuid4().hex
        session = new_tetris_session(
            body.difficulty,
            models,
            seed=uuid.uuid4().int & ((1 << 63) - 1),
        )
        sessions[session_id] = session
        return session_response(session_id, session)

    @router.get("/games/{session_id}")
    def get_game(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown Tetris session")
        return session_response(session_id, session)

    @router.post("/games/{session_id}/place")
    @router.post("/games/{session_id}/human/place")
    def place_piece(
        session_id: str,
        body: TetrisPlacementRequest,
    ) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown Tetris session")
        try:
            with session.lock:
                place_human_candidate(session, body.candidate_index)
                return session_response(session_id, session)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.post("/games/{session_id}/computer/place")
    def place_computer_piece(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="unknown Tetris session")
        try:
            with session.lock:
                place_computer_candidate(session)
                return session_response(session_id, session)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.delete("/games/{session_id}")
    def delete_game(session_id: str) -> dict[str, Any]:
        existed = sessions.pop(session_id, None) is not None
        return {"deleted": existed}

    return router
