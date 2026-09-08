from __future__ import annotations

import os
import random
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


DAVINCI_PROJECT = Path(os.environ.get("DAVINCI_PROJECT", "/code/DaVinciCode"))
DAVINCI_SOURCE = (
    DAVINCI_PROJECT / "src"
    if (DAVINCI_PROJECT / "src").is_dir()
    else DAVINCI_PROJECT
)
if str(DAVINCI_SOURCE) not in sys.path:
    sys.path.insert(0, str(DAVINCI_SOURCE))

from davinci_rl.actions import ActionCodec, ActionKind  # noqa: E402
from davinci_rl.agents import (  # noqa: E402
    ActorPolicyAgent,
    HeuristicAgent,
    PolicyAgent,
)
from davinci_rl.checkpoint import (  # noqa: E402
    INFERENCE_MODEL,
    load_model_artifact,
)
from davinci_rl.config import ModelConfig, TrainConfig  # noqa: E402
from davinci_rl.env import DaVinciEnv  # noqa: E402
from davinci_rl.model import ActorCritic, ActorNetwork  # noqa: E402
from davinci_rl.game_types import (  # noqa: E402
    Color,
    EventType,
    GuessOutcome,
    Phase,
    Value,
)


DAVINCI_DIFFICULTIES: dict[str, dict[str, str]] = {
    "easy": {
        "label": "简单电脑",
        "fallback": "保守型启发式算法",
        "description": "较早停手，适合熟悉规则与操作",
    },
    "hard": {
        "label": "困难电脑",
        "fallback": "进取型启发式算法",
        "description": "利用公开信息持续进行约束推理",
    },
}
DAVINCI_DEFAULT_DIFFICULTY = "hard"

COLOR_NAMES = {Color.BLACK: "黑", Color.WHITE: "白"}
PHASE_NAMES = {
    Phase.SETUP_DRAW: "开局摸牌",
    Phase.SETUP_PLACE: "排列起始牌",
    Phase.TURN_DRAW: "选择摸牌",
    Phase.GUESS_FIRST: "猜测密码",
    Phase.GUESS_AFTER_HIT: "猜中，可继续或停手",
    Phase.PLACE_AFTER_STOP: "暗置摸牌",
    Phase.PLACE_AFTER_MISS: "明置摸牌",
    Phase.TERMINAL: "对局结束",
}


def value_label(value: int) -> str:
    return "—" if value == int(Value.DASH) else str(value)


@dataclass(slots=True)
class DavinciModelSpec:
    difficulty: str
    path: str | None
    agent: Any | None
    update: int | None = None

    @property
    def engine(self) -> str:
        if self.agent is not None:
            return "policy"
        return "heuristic"

    @property
    def engine_label(self) -> str:
        if self.agent is not None:
            return "强化学习模型"
        return DAVINCI_DIFFICULTIES[self.difficulty]["fallback"]

    def response(self) -> dict[str, Any]:
        return {
            **DAVINCI_DIFFICULTIES[self.difficulty],
            "engine": self.engine,
            "engine_label": self.engine_label,
            "model_path": self.path,
            "model_update": self.update,
        }


def _load_policy(path: str, device: torch.device) -> tuple[Any, int | None]:
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Da Vinci checkpoint does not exist: {checkpoint}")
    payload = load_model_artifact(checkpoint, map_location="cpu")
    if payload.get("artifact_type") == INFERENCE_MODEL:
        model_config = ModelConfig(**payload["model_config"])
        actor = ActorNetwork(model_config).to(device)
        actor.load_state_dict(payload["actor"])
        actor.eval()
        return ActorPolicyAgent(actor, device), payload.get("update")

    config = TrainConfig.from_dict(payload["config"])
    model = ActorCritic(config.model).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return PolicyAgent(model, device), payload.get("update")


def load_model_specs(
    easy_model: str | Path | None,
    hard_model: str | Path | None,
    device: str,
) -> dict[str, DavinciModelSpec]:
    device_t = torch.device(device)
    result: dict[str, DavinciModelSpec] = {}
    for difficulty, raw_path in (("easy", easy_model), ("hard", hard_model)):
        path = str(raw_path).strip() if raw_path else ""
        if path:
            agent, update = _load_policy(path, device_t)
            result[difficulty] = DavinciModelSpec(
                difficulty=difficulty,
                path=path,
                agent=agent,
                update=update,
            )
        else:
            result[difficulty] = DavinciModelSpec(
                difficulty=difficulty,
                path=None,
                agent=None,
            )
    return result


@dataclass(slots=True)
class DavinciSession:
    difficulty: str
    env: DaVinciEnv
    ai_agent: Any
    model_spec: DavinciModelSpec
    human_player: int = 0
    notice: dict[str, Any] | None = None


class WebDaVinciEnv(DaVinciEnv):
    """Da Vinci environment with a UI-only override for human guesses.

    The PPO agent keeps the original information-safe action mask. The override
    is active only while applying a human guess so the browser can deliberately
    choose any value, including one contradicted by public information.
    """

    def __init__(self) -> None:
        super().__init__()
        self._human_override_action: int | None = None
        self._human_override_player: int | None = None

    def action_mask(self, candidates: np.ndarray | None = None) -> np.ndarray:
        # Newer training environments expose the candidate-independent mask
        # without arguments; older checkpoints used an optional candidate
        # matrix. Calling without arguments is compatible with both versions.
        mask = super().action_mask()
        action = self._human_override_action
        if (
            action is None
            or self.current_player != self._human_override_player
            or self.phase not in (Phase.GUESS_FIRST, Phase.GUESS_AFTER_HIT)
        ):
            return mask
        decoded = ActionCodec.decode(action)
        opponent = 1 - self.current_player
        if (
            decoded.kind == ActionKind.GUESS
            and decoded.position is not None
            and 0 <= decoded.position < len(self.hands[opponent])
            and not self.hands[opponent][decoded.position].revealed
        ):
            mask[action] = True
        return mask

    def step_human_guess(self, action: int, human_player: int) -> None:
        self._human_override_action = action
        self._human_override_player = human_player
        try:
            self.step(action)
        finally:
            self._human_override_action = None
            self._human_override_player = None


def _fallback_agent(difficulty: str, seed: int) -> Any:
    if difficulty == "easy":
        return HeuristicAgent(continue_threshold=0.80, seed=seed ^ 0x51A7)
    return HeuristicAgent(continue_threshold=0.65, seed=seed ^ 0xD4A1)


def new_session(
    difficulty: str,
    model_specs: dict[str, DavinciModelSpec],
    *,
    seed: int | None = None,
) -> DavinciSession:
    if difficulty not in DAVINCI_DIFFICULTIES:
        raise ValueError(f"unsupported Da Vinci difficulty: {difficulty}")
    resolved_seed = seed if seed is not None else random.SystemRandom().randrange(2**63)
    env = WebDaVinciEnv()
    env.reset(resolved_seed)
    spec = model_specs[difficulty]
    agent = spec.agent or _fallback_agent(difficulty, resolved_seed)
    session = DavinciSession(
        difficulty=difficulty,
        env=env,
        ai_agent=agent,
        model_spec=spec,
    )
    advance_ai(session)
    return session


def advance_ai(session: DavinciSession) -> None:
    first_event = len(session.env.events)
    steps = 0
    while not session.env.terminated and session.env.current_player != session.human_player:
        observation = session.env.observe()
        action = int(session.ai_agent.act(observation, deterministic=True))
        session.env.step(action)
        steps += 1
        if steps > 128:
            raise RuntimeError("Da Vinci AI exceeded 128 consecutive actions")
    session.notice = _ai_notice(session, session.env.events[first_event:])


def _ai_notice(session: DavinciSession, events: list[Any]) -> dict[str, Any] | None:
    ai_player = 1 - session.human_player
    guesses = [
        event
        for event in events
        if event.actor == ai_player and event.event_type == EventType.GUESS
    ]
    if not guesses:
        return None

    lines: list[str] = []
    for event in guesses:
        position = int(event.target_position) + 1
        color = COLOR_NAMES[Color(int(event.color))]
        guessed = f"{color}{value_label(int(event.claimed_value))}"
        if event.outcome == GuessOutcome.CORRECT:
            lines.append(f"电脑猜你的第 {position} 张牌是 {guessed}：猜中，该牌已公开")
        else:
            lines.append(f"电脑猜你的第 {position} 张牌是 {guessed}：猜错")

    for event in events:
        if (
            event.actor == ai_player
            and event.event_type == EventType.PLACE
            and event.revealed_value is not None
        ):
            color = Color(int(event.color))
            card = f"{COLOR_NAMES[color]}{value_label(int(event.revealed_value))}"
            lines.append(f"电脑公开了本回合摸到的新牌：{card}")

    return {
        "title": "电脑行动完毕",
        "lines": lines,
    }


def _auto_place_if_unambiguous(session: DavinciSession) -> None:
    """Place the human's pending card when there is exactly one legal gap."""

    env = session.env
    placement_phases = {
        Phase.SETUP_PLACE,
        Phase.PLACE_AFTER_STOP,
        Phase.PLACE_AFTER_MISS,
    }
    while (
        not env.terminated
        and env.current_player == session.human_player
        and env.phase in placement_phases
    ):
        legal_gaps = env.legal_placement_gaps()
        if len(legal_gaps) != 1:
            return
        env.step(ActionCodec.place(legal_gaps[0]))


def apply_human_command(
    session: DavinciSession,
    *,
    kind: str,
    color: str | None = None,
    position: int | None = None,
    value: int | None = None,
    gap: int | None = None,
) -> None:
    env = session.env
    if kind == "ack":
        if session.notice is None:
            raise ValueError("there is no computer action to acknowledge")
        session.notice = None
        return
    if session.notice is not None:
        raise ValueError("acknowledge the computer action before continuing")
    if env.terminated:
        raise ValueError("game is already finished")
    if env.current_player != session.human_player:
        raise ValueError("it is not the human player's turn")

    if kind == "draw":
        colors = {"black": Color.BLACK, "white": Color.WHITE}
        if color not in colors:
            raise ValueError("draw requires color black or white")
        action = ActionCodec.draw(colors[color])
    elif kind == "guess":
        if position is None or value is None:
            raise ValueError("guess requires position and value")
        action = ActionCodec.guess(int(position), int(value))
    elif kind == "stop":
        action = ActionCodec.stop()
    elif kind == "place":
        if gap is None:
            raise ValueError("place requires gap")
        action = ActionCodec.place(int(gap))
    else:
        raise ValueError(f"unsupported action kind: {kind}")

    if kind == "guess":
        assert isinstance(env, WebDaVinciEnv)
        env.step_human_guess(action, session.human_player)
    else:
        env.step(action)
    _auto_place_if_unambiguous(session)
    advance_ai(session)


def _card_response(card: Any, *, reveal_value: bool) -> dict[str, Any]:
    value = int(card.value) if reveal_value else None
    return {
        "public_id": int(card.public_id),
        "color": "black" if card.color == Color.BLACK else "white",
        "value": value,
        "value_label": None if value is None else value_label(value),
        "revealed": bool(card.revealed),
    }


def _phase_prompt(session: DavinciSession) -> str:
    env = session.env
    if env.terminated:
        return "你获胜了" if env.winner == session.human_player else "电脑获胜了"
    if env.phase == Phase.SETUP_DRAW:
        number = env.setup_draws[session.human_player] + 1
        return f"选择黑色或白色牌堆，取得第 {number} 张起始牌"
    if env.phase == Phase.SETUP_PLACE:
        return "选择一个合法位置，插入刚摸到的牌"
    if env.phase == Phase.TURN_DRAW:
        return "选择本回合要摸取的牌堆颜色"
    if env.phase == Phase.GUESS_FIRST:
        return "选择一张对手暗牌，再猜测它的数字"
    if env.phase == Phase.GUESS_AFTER_HIT:
        return "猜中了！可以继续猜测，或停手保存摸到的牌"
    if env.phase == Phase.PLACE_AFTER_STOP:
        return "把摸到的牌暗置到自己的牌列中"
    if env.phase == Phase.PLACE_AFTER_MISS:
        return "猜错了，请把摸到的牌明置到自己的牌列中"
    return "等待电脑行动"


def _history_response(session: DavinciSession) -> list[dict[str, Any]]:
    env = session.env
    items: list[dict[str, Any]] = []
    for event in env.events[-16:]:
        actor = "human" if event.actor == session.human_player else "ai"
        actor_label = "你" if actor == "human" else "电脑"
        item: dict[str, Any] = {
            "actor": actor,
            "turn": int(event.turn_index) + 1,
        }
        if event.event_type == EventType.DRAW:
            item["kind"] = "draw"
            color = Color(int(event.color))
            item["color"] = "black" if color == Color.BLACK else "white"
            detail = f"{actor_label}选择了{COLOR_NAMES[color]}色牌堆"
            if actor == "human" and event.private_value is not None:
                detail += f"，摸到 {COLOR_NAMES[color]}{value_label(event.private_value)}"
            item["text"] = detail
        elif event.event_type == EventType.GUESS:
            item["kind"] = "guess"
            correct = event.outcome == GuessOutcome.CORRECT
            item.update(
                {
                    "position": event.target_position,
                    "value": event.claimed_value,
                    "correct": correct,
                    "text": (
                        f"{actor_label}猜第 {int(event.target_position) + 1} 张是 "
                        f"{value_label(int(event.claimed_value))}：{'猜中' if correct else '猜错'}"
                    ),
                }
            )
        elif event.event_type == EventType.STOP:
            item.update({"kind": "stop", "text": f"{actor_label}选择停手"})
        elif event.event_type == EventType.PLACE:
            item["kind"] = "place"
            color = Color(int(event.color))
            visible_value = (
                event.private_value if actor == "human" else event.revealed_value
            )
            card_text = COLOR_NAMES[color]
            if visible_value is not None:
                card_text += value_label(int(visible_value))
            else:
                card_text += "色暗牌"
            item.update(
                {
                    "gap": event.placement_gap,
                    "revealed": event.revealed_value is not None,
                    "text": f"{actor_label}将 {card_text} 插入牌列",
                }
            )
        items.append(item)
    return items


def session_response(session_id: str, session: DavinciSession) -> dict[str, Any]:
    env = session.env
    human = session.human_player
    opponent = 1 - human
    terminal = env.terminated

    latest_placed: dict[int, int] = {}
    for event in reversed(env.events):
        if event.event_type == EventType.PLACE and event.actor not in latest_placed:
            latest_placed[event.actor] = int(event.card_id)
        if len(latest_placed) == 2:
            break
    human_has_pending = env.pending_card is not None and env.current_player == human
    opponent_has_pending = env.pending_card is not None and env.current_player == opponent

    human_hand = []
    for position, card in enumerate(env.hands[human]):
        human_hand.append(
            {
                **_card_response(card, reveal_value=True),
                "position": position,
                "is_new": (
                    not human_has_pending
                    and latest_placed.get(human) == int(card.public_id)
                ),
            }
        )
    opponent_candidates = env.candidate_matrix(human, opponent)
    opponent_hand: list[dict[str, Any]] = []
    for position, card in enumerate(env.hands[opponent]):
        reveal = bool(card.revealed)
        opponent_hand.append(
            {
                **_card_response(card, reveal_value=reveal),
                "position": position,
                "candidates": [
                    int(value) for value in np.flatnonzero(opponent_candidates[position])
                ],
                "wrong_guesses": sorted(
                    int(value)
                    for value in env.wrong_guesses[opponent].get(card.public_id, ())
                ),
                "is_new": (
                    not opponent_has_pending
                    and latest_placed.get(opponent) == int(card.public_id)
                ),
            }
        )

    legal_draws: list[str] = []
    placement_gaps: list[int] = []
    guesses: list[dict[str, Any]] = []
    can_stop = False
    if not terminal and env.current_player == human and session.notice is None:
        mask = env.action_mask()
        for name, color in (("black", Color.BLACK), ("white", Color.WHITE)):
            if mask[ActionCodec.draw(color)]:
                legal_draws.append(name)
        placement_gaps = [
            gap for gap in env.legal_placement_gaps() if mask[ActionCodec.place(gap)]
        ]
        if env.phase in (Phase.GUESS_FIRST, Phase.GUESS_AFTER_HIT):
            for position, card in enumerate(env.hands[opponent]):
                if not card.revealed:
                    guesses.append({"position": position, "values": list(range(13))})
        can_stop = bool(mask[ActionCodec.stop()])

    pending_card = None
    if env.pending_card is not None and env.current_player == human:
        pending_card = _card_response(env.pending_card, reveal_value=True)
        pending_card["is_new"] = True

    winner = None
    if terminal:
        winner = "human" if env.winner == human else "ai"

    return {
        "session_id": session_id,
        "difficulty": session.difficulty,
        "difficulty_label": DAVINCI_DIFFICULTIES[session.difficulty]["label"],
        "engine": session.model_spec.engine,
        "engine_label": session.model_spec.engine_label,
        "model_path": session.model_spec.path,
        "model_update": session.model_spec.update,
        "human_player": human,
        "human_first": env.first_player == human,
        "current_player": (
            None if terminal else ("human" if env.current_player == human else "ai")
        ),
        "phase": env.phase.name.lower(),
        "phase_label": PHASE_NAMES[env.phase],
        "prompt": _phase_prompt(session),
        "terminal": terminal,
        "winner": winner,
        "turn": int(env.turn_index) + 1,
        "correct_this_turn": int(env.correct_this_turn),
        "pools": {
            "black": len(env.pools[Color.BLACK]),
            "white": len(env.pools[Color.WHITE]),
        },
        "setup_remaining": max(0, 4 - int(env.setup_draws[human])),
        "human_hand": human_hand,
        "opponent_hand": opponent_hand,
        "pending_card": pending_card,
        "notice": session.notice,
        "actions": {
            "draw_colors": legal_draws,
            "placement_gaps": placement_gaps,
            "guesses": guesses,
            "can_stop": can_stop,
        },
        "history": _history_response(session),
    }


class DavinciGameCreate(BaseModel):
    difficulty: str = Field(default=DAVINCI_DEFAULT_DIFFICULTY)


class DavinciActionRequest(BaseModel):
    action: str
    color: str | None = None
    position: int | None = None
    value: int | None = None
    gap: int | None = None


def create_davinci_router(
    easy_model: str | Path | None,
    hard_model: str | Path | None,
    device: str = "cpu",
) -> APIRouter:
    model_specs = load_model_specs(easy_model, hard_model, device)
    sessions: dict[str, DavinciSession] = {}
    router = APIRouter(prefix="/api/davinci", tags=["davinci"])

    @router.get("/info")
    def info() -> dict[str, Any]:
        return {
            "game": "davinci_code",
            "device": device,
            "default_difficulty": DAVINCI_DEFAULT_DIFFICULTY,
            "difficulties": {
                difficulty: spec.response()
                for difficulty, spec in model_specs.items()
            },
        }

    @router.post("/games")
    def create_game(body: DavinciGameCreate) -> dict[str, Any]:
        if body.difficulty not in DAVINCI_DIFFICULTIES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported Da Vinci difficulty: {body.difficulty}",
            )
        session_id = uuid.uuid4().hex
        session = new_session(
            body.difficulty,
            model_specs,
            seed=uuid.uuid4().int & ((1 << 63) - 1),
        )
        sessions[session_id] = session
        return session_response(session_id, session)

    @router.get("/games/{session_id}")
    def get_game(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail="unknown Da Vinci session",
            )
        return session_response(session_id, session)

    @router.post("/games/{session_id}/action")
    def perform_action(
        session_id: str,
        body: DavinciActionRequest,
    ) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail="unknown Da Vinci session",
            )
        try:
            apply_human_command(
                session,
                kind=body.action,
                color=body.color,
                position=body.position,
                value=body.value,
                gap=body.gap,
            )
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return session_response(session_id, session)

    @router.delete("/games/{session_id}")
    def delete_game(session_id: str) -> dict[str, Any]:
        existed = sessions.pop(session_id, None) is not None
        return {"deleted": existed}

    return router
