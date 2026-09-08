const PASS_ACTION = 64;
const DIFFICULTIES = {
  easy: {label: "简单电脑", sims: 100},
  hard: {label: "困难电脑", sims: 200},
  unbeatable: {label: "无敌电脑", sims: 400},
};
const PLAYER_LABELS = {
  black: "黑棋",
  white: "白棋",
  draw: "和棋",
};
const ACTOR_LABELS = {
  human: "人类",
  ai: "AI",
  auto: "自动",
};


export function setupOthello({api, delay, showView}) {
  const backHomeEl = document.getElementById("backHome");
  const backDifficultyEl = document.getElementById("backDifficulty");
  const difficultyButtons = document.querySelectorAll("[data-difficulty]");
  const difficultySubtitleEl = document.getElementById("difficultySubtitle");
  const gameTitleEl = document.getElementById("gameTitle");
  const boardEl = document.getElementById("board");
  const resultEl = document.getElementById("result");
  const statusEl = document.getElementById("status");
  const blackScoreEl = document.getElementById("blackScore");
  const whiteScoreEl = document.getElementById("whiteScore");
  const historyEl = document.getElementById("history");
  const modeEl = document.getElementById("mode");
  const newGameEl = document.getElementById("newGame");
  const stepEl = document.getElementById("step");

  let game = null;
  let busy = false;
  let gameToken = 0;
  let turnController = null;
  let selectedDifficulty = "hard";

  function cellAction(row, col) {
    return row * 8 + col;
  }

  function pointAction(point) {
    return cellAction(point.row, point.col);
  }

  function playerLabel(player) {
    return PLAYER_LABELS[player] || player || "";
  }

  function actorLabel(actor) {
    return ACTOR_LABELS[actor] || actor || "";
  }

  function difficultyLabel(difficulty) {
    const config = DIFFICULTIES[difficulty] || DIFFICULTIES.hard;
    return config.label;
  }

  function updateGameTitle(difficulty = selectedDifficulty) {
    gameTitleEl.textContent = `黑白棋（${difficultyLabel(difficulty)}）`;
  }

  async function loadInfo() {
    try {
      const info = await api("/api/info");
      if (Number.isInteger(info.model_iteration)) {
        const modelNumber = String(info.model_iteration).padStart(3, "0");
        difficultySubtitleEl.textContent = `选择电脑难度（iter_${modelNumber}）`;
      }
    } catch (error) {
      console.warn("无法读取黑白棋模型信息", error);
    }
  }

  function humanPlayerForMode(mode) {
    if (mode === "human_black") return "black";
    if (mode === "human_white") return "white";
    return null;
  }

  function isHumanTurn(data) {
    const human = humanPlayerForMode(data.mode);
    return human !== null && data.player === human && !data.terminal;
  }

  function actorForPlayer(data, player) {
    const human = humanPlayerForMode(data.mode);
    if (human === null) return "AI";
    return player === human ? "人类" : "AI";
  }

  function playerWithActor(data, player) {
    return `${playerLabel(player)}（${actorForPlayer(data, player)}）`;
  }

  function shouldAutoStep(data) {
    if (!data || data.terminal) return false;
    if (data.legal.length === 1 && data.legal[0] === PASS_ACTION) return true;
    const human = humanPlayerForMode(data.mode);
    return human !== null && data.player !== human;
  }

  function statusText(data) {
    if (!data) return "";
    return data.terminal ? "对局结束" : `轮到${playerLabel(data.player)}`;
  }

  function resultText(data) {
    if (!data || !data.terminal) return "";
    if (data.winner === "draw") return "平局！";
    const loser = data.winner === "black" ? "white" : "black";
    return `${playerWithActor(data, data.winner)}胜，${playerWithActor(data, loser)}负！`;
  }

  function resultHistoryLines(data) {
    if (!data || !data.terminal) return [];
    if (data.winner === "draw") {
      return [
        `${playerWithActor(data, "black")}平`,
        `${playerWithActor(data, "white")}平`,
      ];
    }
    const loser = data.winner === "black" ? "white" : "black";
    return [
      `${playerWithActor(data, data.winner)}胜`,
      `${playerWithActor(data, loser)}负`,
    ];
  }

  function abortThinking() {
    if (turnController) {
      turnController.abort();
      turnController = null;
    }
  }

  function render(data) {
    game = data;
    sessionStorage.setItem("othello_session", data.session_id);
    if (data.difficulty) selectedDifficulty = data.difficulty;
    updateGameTitle(data.difficulty);
    statusEl.textContent = statusText(data);
    resultEl.textContent = resultText(data);
    blackScoreEl.textContent = data.black;
    whiteScoreEl.textContent = data.white;
    stepEl.disabled = busy || data.mode !== "ai_vs_ai" || data.terminal;

    boardEl.innerHTML = "";
    const legal = new Set(data.legal);
    const lastMove = data.last_move && !data.last_move.pass ? data.last_move : null;
    const lastMoveAction = lastMove ? pointAction(lastMove) : null;
    const flippedActions = new Set((lastMove?.flips || []).map(pointAction));
    const canHumanMove = isHumanTurn(data) && !busy;
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const action = cellAction(row, col);
        const cell = document.createElement("button");
        cell.className = "cell";
        cell.type = "button";
        cell.disabled = true;
        if (legal.has(action) && canHumanMove) {
          cell.classList.add("legal");
          cell.disabled = false;
          cell.addEventListener("click", () => playMove(row, col));
        }
        if (flippedActions.has(action)) cell.classList.add("flipped");
        if (action === lastMoveAction) cell.classList.add("last-move");
        const value = data.board[row][col];
        if (value !== 0) {
          const disc = document.createElement("div");
          disc.className = `disc ${value === 1 ? "black" : "white"}`;
          cell.appendChild(disc);
        }
        boardEl.appendChild(cell);
      }
    }

    historyEl.innerHTML = "";
    for (const move of data.history || []) {
      const item = document.createElement("div");
      const player = playerLabel(move.player);
      const actor = actorLabel(move.actor);
      const prefix = player ? `${player}（${actor}）` : actor;
      item.textContent = move.pass
        ? `${prefix}：跳过（无有效落子位置）`
        : `${prefix}：（${move.row + 1}，${move.col + 1}）`;
      historyEl.appendChild(item);
    }
    for (const line of resultHistoryLines(data)) {
      const item = document.createElement("div");
      item.className = "history-result";
      item.textContent = line;
      historyEl.appendChild(item);
    }
  }

  async function requestAiStep(token) {
    const controller = new AbortController();
    turnController = controller;
    try {
      const data = await api(`/api/games/${game.session_id}/step`, {
        method: "POST",
        signal: controller.signal,
      });
      return token === gameToken ? data : null;
    } catch (error) {
      if (error.name === "AbortError") return null;
      throw error;
    } finally {
      if (turnController === controller) turnController = null;
    }
  }

  async function continueAutoPlay(token = gameToken) {
    while (token === gameToken && shouldAutoStep(game)) {
      busy = true;
      render(game);
      statusEl.textContent = game.legal.length === 1 && game.legal[0] === PASS_ACTION
        ? "无棋可下，自动跳过..."
        : "电脑思考中...";
      const data = await requestAiStep(token);
      if (!data || token !== gameToken) return;
      render(data);
      await delay(220);
    }
    if (token === gameToken) {
      busy = false;
      render(game);
    }
  }

  async function newGame() {
    const token = ++gameToken;
    abortThinking();
    busy = true;
    showView("othelloGame");
    updateGameTitle();
    resultEl.textContent = "";
    statusEl.textContent = "正在开局...";
    try {
      const data = await api("/api/games", {
        method: "POST",
        body: JSON.stringify({mode: modeEl.value, difficulty: selectedDifficulty}),
      });
      if (token !== gameToken) return;
      busy = false;
      render(data);
      await continueAutoPlay(token);
    } catch (error) {
      if (token !== gameToken || error.name === "AbortError") return;
      busy = false;
      statusEl.textContent = error.message;
    }
  }

  async function playMove(row, col) {
    if (!game || busy || !isHumanTurn(game)) return;
    const token = gameToken;
    busy = true;
    render(game);
    try {
      statusEl.textContent = "正在落子...";
      const data = await api(`/api/games/${game.session_id}/move`, {
        method: "POST",
        body: JSON.stringify({row, col}),
      });
      if (token !== gameToken) return;
      render(data);
      await delay(220);
      await continueAutoPlay(token);
    } catch (error) {
      if (token !== gameToken) return;
      busy = false;
      render(game);
      statusEl.textContent = error.message;
    }
  }

  async function stepAI() {
    if (!game || busy) return;
    const token = gameToken;
    busy = true;
    render(game);
    statusEl.textContent = "电脑思考中...";
    try {
      const data = await requestAiStep(token);
      if (!data || token !== gameToken) return;
      busy = false;
      render(data);
    } catch (error) {
      if (token !== gameToken) return;
      busy = false;
      statusEl.textContent = error.message;
    }
  }

  function leaveGame(nextView) {
    ++gameToken;
    abortThinking();
    busy = false;
    showView(nextView);
  }

  backHomeEl.addEventListener("click", () => leaveGame("hub"));
  backDifficultyEl.addEventListener(
    "click",
    () => leaveGame("othelloDifficulty"),
  );
  for (const button of difficultyButtons) {
    button.addEventListener("click", () => {
      selectedDifficulty = button.dataset.difficulty || "hard";
      updateGameTitle();
      newGame().catch((error) => {
        statusEl.textContent = error.message;
      });
    });
  }
  newGameEl.addEventListener("click", () => {
    newGame().catch((error) => {
      statusEl.textContent = error.message;
    });
  });
  stepEl.addEventListener("click", stepAI);
  updateGameTitle();

  return {
    loadInfo,
    open: () => showView("othelloDifficulty"),
  };
}
