const PIECE_ORDER = ["I", "J", "L", "O", "S", "T", "Z"];
const PREVIEW_CELLS = {
  I: [[0, 1], [1, 1], [2, 1], [3, 1]],
  J: [[0, 0], [0, 1], [1, 1], [2, 1]],
  L: [[2, 0], [0, 1], [1, 1], [2, 1]],
  O: [[1, 0], [2, 0], [1, 1], [2, 1]],
  S: [[1, 0], [2, 0], [0, 1], [1, 1]],
  T: [[1, 0], [0, 1], [1, 1], [2, 1]],
  Z: [[0, 0], [1, 0], [1, 1], [2, 1]],
};


export function setupTetris({api, showView}) {
  const elements = {
    difficultyView: document.getElementById("tetrisDifficultyView"),
    gameView: document.getElementById("tetrisGameView"),
    title: document.getElementById("tetrisTitle"),
    roundStatus: document.getElementById("tetrisRoundStatus"),
    roundMessage: document.getElementById("tetrisRoundMessage"),
    humanBoard: document.getElementById("tetrisHumanBoard"),
    computerBoard: document.getElementById("tetrisComputerBoard"),
    humanNextPreview: document.getElementById("tetrisHumanNextPreview")
      || document.getElementById("tetrisNextPreview"),
    computerNextPreview: document.getElementById("tetrisComputerNextPreview"),
    humanPieceNames: document.getElementById("tetrisHumanPieceNames")
      || document.getElementById("tetrisPieceNames"),
    computerPieceNames: document.getElementById("tetrisComputerPieceNames"),
    humanSequence: document.getElementById("tetrisHumanSequence")
      || document.getElementById("tetrisSequence"),
    computerSequence: document.getElementById("tetrisComputerSequence"),
    humanScore: document.getElementById("tetrisHumanScore"),
    humanLines: document.getElementById("tetrisHumanLines"),
    humanPieces: document.getElementById("tetrisHumanPieces"),
    computerScore: document.getElementById("tetrisComputerScore"),
    computerLines: document.getElementById("tetrisComputerLines"),
    computerPieces: document.getElementById("tetrisComputerPieces"),
    aiState: document.getElementById("tetrisAiState"),
    result: document.getElementById("tetrisResult"),
    controls: document.getElementById("tetrisControls"),
    dealerInfo: document.getElementById("tetrisDealerInfo"),
    playerInfo: document.getElementById("tetrisPlayerInfo"),
    speedInfo: document.getElementById("tetrisSpeedInfo"),
    newGame: document.getElementById("tetrisNewGame"),
  };

  let info = null;
  let state = null;
  let sessionId = null;
  let difficulty = "bag";
  let selectedIndex = null;
  let busy = false;
  let humanBusy = false;
  let computerBusy = false;
  let humanFallTimer = null;
  let computerFallTimer = null;
  let humanFallY = -1;
  let computerFallY = -1;
  let humanLanded = false;
  let computerLanded = false;

  function currentCandidate() {
    return state?.candidates?.find((candidate) => candidate.index === selectedIndex) || null;
  }

  function orientationKey(piece, rotation) {
    if (piece === "O") return 0;
    if (["I", "S", "Z"].includes(piece)) return rotation % 2;
    return rotation % 4;
  }

  function hasSameOrientation(left, right) {
    const piece = state?.human.current_piece;
    return piece && (
      orientationKey(piece, left.rotation) === orientationKey(piece, right.rotation)
    );
  }

  function candidateLeft(candidate) {
    return Math.min(...candidate.cells.map(([x]) => x));
  }

  function candidateCenter(candidate) {
    return candidate.cells.reduce((sum, [x]) => sum + x, 0) / candidate.cells.length;
  }

  function chooseInitialCandidate() {
    const candidates = state?.candidates || [];
    if (!candidates.length) {
      selectedIndex = null;
      return;
    }
    const flat = candidates.filter((candidate) => candidate.rotation === 0);
    const pool = flat.length ? flat : candidates;
    const selected = [...pool].sort((left, right) => {
      const leftCenter = left.cells.reduce((sum, cell) => sum + cell[0], 0) / 4;
      const rightCenter = right.cells.reduce((sum, cell) => sum + cell[0], 0) / 4;
      return Math.abs(leftCenter - 4.5) - Math.abs(rightCenter - 4.5)
        || right.y - left.y
        || left.path_length - right.path_length;
    })[0];
    selectedIndex = selected.index;
  }

  function renderBoard(
    element,
    board,
    landing = null,
    fallY = null,
    piece = null,
    landed = false,
    fallDurationMs = 150,
  ) {
    element.style.setProperty("--tetris-fall-duration", `${fallDurationMs}ms`);
    const landingCells = new Set(
      (landing?.cells || [])
        .filter(([x, y]) => x >= 0 && x < 10 && y >= 0 && y < 20)
        .map(([x, y]) => `${x},${y}`),
    );
    const offset = landing && fallY !== null ? fallY - landing.y : 0;
    const activeCells = new Set(
      (landing?.cells || [])
        .map(([x, y]) => [x, y + offset])
        .filter(([x, y]) => x >= 0 && x < 10 && y >= 0 && y < 20)
        .map(([x, y]) => `${x},${y}`),
    );
    const fragment = document.createDocumentFragment();
    for (let y = 0; y < 20; y += 1) {
      for (let x = 0; x < 10; x += 1) {
        const cell = document.createElement("div");
        cell.className = "tetris-cell";
        const value = Number(board?.[y]?.[x] || 0);
        if (value > 0) {
          const occupiedPiece = PIECE_ORDER[value - 1];
          cell.classList.add("filled", `piece-${occupiedPiece.toLowerCase()}`);
        } else if (piece && activeCells.has(`${x},${y}`)) {
          cell.classList.add(
            "filled",
            landed ? "settled-piece" : "active-piece",
            `piece-${piece.toLowerCase()}`,
          );
        } else if (piece && landingCells.has(`${x},${y}`)) {
          cell.classList.add("filled", "ghost-piece", `piece-${piece.toLowerCase()}`);
        }
        cell.dataset.column = String(x);
        fragment.append(cell);
      }
    }
    element.replaceChildren(fragment);
  }

  function renderPreview(element, piece) {
    if (!element) return;
    const occupied = new Set((PREVIEW_CELLS[piece] || []).map(([x, y]) => `${x},${y}`));
    const fragment = document.createDocumentFragment();
    for (let y = 0; y < 4; y += 1) {
      for (let x = 0; x < 4; x += 1) {
        const cell = document.createElement("div");
        cell.className = "tetris-mini-cell";
        if (piece && occupied.has(`${x},${y}`)) {
          cell.classList.add("filled", `piece-${piece.toLowerCase()}`);
        }
        fragment.append(cell);
      }
    }
    element.replaceChildren(fragment);
  }

  function renderSequence(element, pieces) {
    if (!element) return;
    const fragment = document.createDocumentFragment();
    for (const piece of pieces || []) {
      const token = document.createElement("span");
      token.className = `tetris-piece-token piece-${piece.toLowerCase()}`;
      token.textContent = piece;
      fragment.append(token);
    }
    element.replaceChildren(fragment);
  }

  function formatStep(label, step) {
    if (!step) return "";
    const details = [];
    if (step.lines_cleared) details.push(`消除 ${step.lines_cleared} 行`);
    if (step.spin_label) details.push(step.spin_label);
    if (step.score_delta) details.push(`+${step.score_delta} 分`);
    return `${label}${details.length ? `：${details.join(" · ")}` : "：完成落子"}`;
  }

  function render({humanBoard = true, computerBoard = true} = {}) {
    if (!state) return;
    const selected = currentCandidate();
    elements.title.textContent = `俄罗斯方块竞技（${state.difficulty_label}）`;
    elements.roundStatus.textContent = state.terminal
      ? "两边对局均已结束"
      : `我：第 ${state.human.piece_number} 块 · 电脑：第 ${state.computer.piece_number} 块`;
    if (humanBoard) {
      renderBoard(
        elements.humanBoard,
        state.human.board,
        selected,
        humanFallY,
        state.human.current_piece,
        humanLanded,
      );
    }
    if (computerBoard) {
      renderBoard(
        elements.computerBoard,
        state.computer.board,
        state.computer_target,
        computerFallY,
        state.computer.current_piece,
        computerLanded,
        Math.min(150, Math.round(state.computer.fall_delay_ms * 0.75)),
      );
    }
    renderPreview(elements.humanNextPreview, state.human.next_piece);
    renderPreview(elements.computerNextPreview, state.computer.next_piece);
    if (elements.humanPieceNames) {
      elements.humanPieceNames.textContent = `当前 ${state.human.current_piece || "—"} · 下一块 ${state.human.next_piece || "—"}`;
    }
    if (elements.computerPieceNames) {
      elements.computerPieceNames.textContent = `当前 ${state.computer.current_piece || "—"} · 下一块 ${state.computer.next_piece || "—"}`;
    }

    elements.humanScore.textContent = state.human.score.toLocaleString("zh-CN");
    elements.humanLines.textContent = state.human.lines;
    elements.humanPieces.textContent = state.human.pieces;
    elements.computerScore.textContent = state.computer.score.toLocaleString("zh-CN");
    elements.computerLines.textContent = state.computer.lines;
    elements.computerPieces.textContent = state.computer.pieces;
    elements.dealerInfo.textContent = state.dealer_label;
    elements.playerInfo.textContent = state.player_label;
    if (elements.speedInfo) {
      elements.speedInfo.textContent = `我 ${(state.human.fall_delay_ms / 1000).toFixed(1)} 秒/格 · 电脑 ${(state.computer.fall_delay_ms / 1000).toFixed(1)} 秒/格`;
    }

    renderSequence(elements.humanSequence, state.recent_pieces?.human);
    renderSequence(elements.computerSequence, state.recent_pieces?.computer);

    if (busy) {
      elements.roundMessage.textContent = "正在创建两边独立对局…";
    } else if (humanBusy) {
      elements.roundMessage.textContent = "你的方块已落地，正在生成下一块…";
    } else if (state.human.finished) {
      elements.roundMessage.textContent = "你的对局已结束；电脑对局仍会独立继续";
    } else if (state.last_round?.human) {
      elements.roundMessage.textContent = [
        formatStep(`你（${state.last_round.human.piece}）`, state.last_round.human),
        "新方块已经开始独立下落",
      ].join("\n");
      elements.roundMessage.style.whiteSpace = "pre-line";
    } else {
      elements.roundMessage.textContent = "方块正在自动下落，可随时移动、旋转或硬降";
    }
    elements.aiState.textContent = state.computer.finished
      ? "电脑对局已结束"
      : computerBusy
      ? "锁定并生成下一块…"
      : "独立下落中…";

    const resultMessages = {
      human: "你赢了！",
      computer: "玩家 AI 获胜",
      draw: "本局平手",
    };
    elements.result.textContent = state.terminal ? resultMessages[state.winner] || "本局结束" : "";
    for (const button of elements.controls.querySelectorAll("button")) {
      button.disabled = (
        busy
        || humanBusy
        || state.human.finished
        || !selected
        || humanLanded
      );
    }
    elements.newGame.disabled = busy;
  }

  function stopHumanTimer() {
    if (humanFallTimer !== null) {
      window.clearTimeout(humanFallTimer);
      humanFallTimer = null;
    }
  }

  function stopComputerTimer() {
    if (computerFallTimer !== null) {
      window.clearTimeout(computerFallTimer);
      computerFallTimer = null;
    }
  }

  function stopAllFallTimers() {
    stopHumanTimer();
    stopComputerTimer();
  }

  function beginHumanPiece() {
    stopHumanTimer();
    const target = currentCandidate();
    humanFallY = Math.min(-1, target?.y ?? -1);
    humanLanded = !target || Boolean(state?.human.finished);
    render({computerBoard: false});
    scheduleHumanStep();
  }

  function beginComputerPiece() {
    stopComputerTimer();
    const target = state?.computer_target || null;
    computerFallY = Math.min(-1, target?.y ?? -1);
    computerLanded = !target || Boolean(state?.computer.finished);
    render({humanBoard: false});
    scheduleComputerStep();
  }

  function beginIndependentGames() {
    beginHumanPiece();
    beginComputerPiece();
  }

  function scheduleHumanStep() {
    stopHumanTimer();
    if (!state || state.human.finished || busy || humanBusy || humanLanded) return;
    humanFallTimer = window.setTimeout(
      advanceHumanOneCell,
      state.human.fall_delay_ms,
    );
  }

  function scheduleComputerStep() {
    stopComputerTimer();
    if (
      !state
      || state.computer.finished
      || busy
      || computerBusy
      || computerLanded
    ) return;
    computerFallTimer = window.setTimeout(
      advanceComputerOneCell,
      state.computer.fall_delay_ms,
    );
  }

  function advanceOneCell(currentY, target, landed) {
    if (landed || !target) return {y: currentY, landed: true};
    const y = Math.min(currentY + 1, target.y);
    return {y, landed: y >= target.y};
  }

  function advanceHumanOneCell() {
    humanFallTimer = null;
    if (!state || state.human.finished || busy || humanBusy) return;
    const step = advanceOneCell(humanFallY, currentCandidate(), humanLanded);
    humanFallY = step.y;
    humanLanded = step.landed;
    render({computerBoard: false});
    if (humanLanded) {
      commitHumanPiece();
    } else {
      scheduleHumanStep();
    }
  }

  function advanceComputerOneCell() {
    computerFallTimer = null;
    if (!state || state.computer.finished || busy || computerBusy) return;
    const step = advanceOneCell(
      computerFallY,
      state.computer_target,
      computerLanded,
    );
    computerFallY = step.y;
    computerLanded = step.landed;
    render({humanBoard: false});
    if (computerLanded) {
      commitComputerPiece();
    } else {
      scheduleComputerStep();
    }
  }

  function applyServerState(nextState) {
    if (!state || nextState.revision >= state.revision) {
      state = nextState;
    }
  }

  function softDrop() {
    if (busy || humanBusy || state?.human.finished || humanLanded) return;
    const step = advanceOneCell(humanFallY, currentCandidate(), humanLanded);
    humanFallY = step.y;
    humanLanded = step.landed;
    render({computerBoard: false});
    if (humanLanded) commitHumanPiece();
  }

  function hardDrop() {
    if (busy || humanBusy || state?.human.finished || humanLanded) return;
    const target = currentCandidate();
    if (!target) return;
    humanFallY = target.y;
    humanLanded = true;
    render({computerBoard: false});
    commitHumanPiece();
  }

  function setSelected(candidate) {
    if (!candidate || humanLanded || candidate.y < humanFallY) return;
    selectedIndex = candidate.index;
    humanLanded = humanFallY >= candidate.y;
    render({computerBoard: false});
    if (humanLanded) commitHumanPiece();
  }

  function candidateAtHorizontalPosition(current, left, fallbackY) {
    const options = (state?.candidates || []).filter((candidate) => (
      hasSameOrientation(candidate, current)
      && candidateLeft(candidate) === left
      && candidate.y >= humanFallY
    ));
    return [...options].sort((left, right) => (
      Number(left.rotation !== current.rotation) - Number(right.rotation !== current.rotation)
      || Math.abs(left.y - fallbackY) - Math.abs(right.y - fallbackY)
      || right.y - left.y
      || left.path_length - right.path_length
    ))[0] || null;
  }

  function moveHorizontal(direction) {
    if (busy || humanBusy || state?.human.finished || humanLanded) return;
    const current = currentCandidate();
    if (!current) return;
    const positions = [...new Set(
      state.candidates
        .filter((candidate) => (
          hasSameOrientation(candidate, current)
          && candidate.y >= humanFallY
        ))
        .map(candidateLeft),
    )].sort((a, b) => a - b);
    const currentLeft = candidateLeft(current);
    const targetLeft = direction < 0
      ? [...positions].reverse().find((left) => left < currentLeft)
      : positions.find((left) => left > currentLeft);
    if (targetLeft !== undefined) {
      setSelected(candidateAtHorizontalPosition(current, targetLeft, current.y));
    }
  }

  function rotate(direction) {
    if (busy || humanBusy || state?.human.finished || humanLanded) return;
    const current = currentCandidate();
    if (!current) return;
    const targetRotation = (current.rotation + direction + 4) % 4;
    const piece = state.human.current_piece;
    const targetOrientation = orientationKey(piece, targetRotation);
    const options = state.candidates.filter((candidate) => (
      orientationKey(piece, candidate.rotation) === targetOrientation
      && candidate.y >= humanFallY
    ));
    if (!options.length) return;
    const target = [...options].sort((left, right) => (
      Math.abs(candidateCenter(left) - candidateCenter(current))
        - Math.abs(candidateCenter(right) - candidateCenter(current))
      || Number(left.rotation !== targetRotation) - Number(right.rotation !== targetRotation)
      || Math.abs(left.y - current.y) - Math.abs(right.y - current.y)
      || left.path_length - right.path_length
    ))[0];
    setSelected(target);
  }

  async function commitHumanPiece() {
    const selected = currentCandidate();
    if (!selected || busy || humanBusy || state?.human.finished || !sessionId) return;
    stopHumanTimer();
    humanBusy = true;
    const activeSession = sessionId;
    render({computerBoard: false});
    let advanced = false;
    try {
      const nextState = await api(`/api/tetris/games/${activeSession}/human/place`, {
        method: "POST",
        body: JSON.stringify({candidate_index: selected.index}),
      });
      if (sessionId !== activeSession) return;
      applyServerState(nextState);
      chooseInitialCandidate();
      advanced = true;
    } catch (error) {
      if (sessionId === activeSession) {
        window.alert(`无法锁定你的方块：${error.message}`);
      }
    } finally {
      if (sessionId !== activeSession) return;
      humanBusy = false;
      if (advanced && !state.human.finished) beginHumanPiece();
      else render({computerBoard: false});
    }
  }

  async function commitComputerPiece() {
    if (busy || computerBusy || state?.computer.finished || !sessionId) return;
    stopComputerTimer();
    computerBusy = true;
    const activeSession = sessionId;
    render({humanBoard: false});
    let advanced = false;
    try {
      const nextState = await api(`/api/tetris/games/${activeSession}/computer/place`, {
        method: "POST",
      });
      if (sessionId !== activeSession) return;
      applyServerState(nextState);
      advanced = true;
    } catch (error) {
      if (sessionId === activeSession) {
        window.alert(`无法锁定电脑方块：${error.message}`);
      }
    } finally {
      if (sessionId !== activeSession) return;
      computerBusy = false;
      if (advanced && !state.computer.finished) beginComputerPiece();
      else {
        render({humanBoard: false});
      }
    }
  }

  function control(action) {
    if (action === "left") moveHorizontal(-1);
    if (action === "right") moveHorizontal(1);
    if (action === "rotate_ccw") rotate(-1);
    if (action === "rotate_cw") rotate(1);
    if (action === "soft_drop") softDrop();
    if (action === "hard_drop") hardDrop();
  }

  async function start(selectedDifficulty = difficulty) {
    if (busy) return;
    stopAllFallTimers();
    busy = true;
    difficulty = selectedDifficulty;
    const previousSession = sessionId;
    let started = false;
    try {
      state = await api("/api/tetris/games", {
        method: "POST",
        body: JSON.stringify({difficulty}),
      });
      sessionId = state.session_id;
      humanBusy = false;
      computerBusy = false;
      chooseInitialCandidate();
      started = true;
      showView("tetrisGame");
      if (previousSession) {
        api(`/api/tetris/games/${previousSession}`, {method: "DELETE"}).catch(() => {});
      }
    } catch (error) {
      window.alert(`无法开始俄罗斯方块：${error.message}`);
    } finally {
      busy = false;
      if (started && state && sessionId && !state.terminal) {
        beginIndependentGames();
      } else {
        render();
      }
    }
  }

  async function loadInfo() {
    try {
      info = await api("/api/tetris/info");
      for (const [key, item] of Object.entries(info.difficulties || {})) {
        const description = document.querySelector(`[data-tetris-description="${key}"]`);
        if (!description) continue;
        description.textContent = item.description;
      }
    } catch (error) {
      for (const description of document.querySelectorAll("[data-tetris-description]")) {
        description.textContent = `配置读取失败：${error.message}`;
      }
    }
  }

  elements.controls.addEventListener("click", (event) => {
    const button = event.target.closest("[data-tetris-control]");
    if (button) control(button.dataset.tetrisControl);
  });

  elements.humanBoard.addEventListener("click", (event) => {
    if (busy || humanBusy || state?.human.finished) return;
    const cell = event.target.closest(".tetris-cell");
    const current = currentCandidate();
    if (!cell || !current) return;
    const column = Number(cell.dataset.column);
    const options = state.candidates.filter((candidate) => (
      candidate.rotation === current.rotation
      && candidate.y >= humanFallY
    ));
    const target = [...options].sort((left, right) => {
      const leftCenter = left.cells.reduce((sum, item) => sum + item[0], 0) / 4;
      const rightCenter = right.cells.reduce((sum, item) => sum + item[0], 0) / 4;
      return Math.abs(leftCenter - column) - Math.abs(rightCenter - column)
        || right.y - left.y
        || left.path_length - right.path_length;
    })[0];
    setSelected(target);
  });

  document.addEventListener("keydown", (event) => {
    if (elements.gameView.hidden || busy) return;
    const keyActions = {
      ArrowLeft: "left",
      ArrowRight: "right",
      ArrowDown: "soft_drop",
      ArrowUp: "rotate_cw",
      d: "rotate_cw",
      D: "rotate_cw",
      a: "rotate_ccw",
      A: "rotate_ccw",
      " ": "hard_drop",
    };
    const action = keyActions[event.key];
    if (!action) return;
    event.preventDefault();
    control(action);
  });

  for (const button of document.querySelectorAll("[data-tetris-difficulty]")) {
    button.addEventListener("click", () => start(button.dataset.tetrisDifficulty));
  }
  document.getElementById("backHomeFromTetris").addEventListener("click", () => showView("hub"));
  document.getElementById("backTetrisDifficulty").addEventListener("click", () => {
    stopAllFallTimers();
    showView("tetrisDifficulty");
  });
  elements.newGame.addEventListener("click", () => start(difficulty));

  return {
    open() {
      showView("tetrisDifficulty");
      if (!info) loadInfo();
    },
    loadInfo,
  };
}
