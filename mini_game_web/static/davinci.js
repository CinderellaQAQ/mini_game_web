export function setupDavinci({api, showView}) {
  const backHomeEl = document.getElementById("backHomeFromDavinci");
  const difficultyButtons = document.querySelectorAll("[data-davinci-difficulty]");
  const titleEl = document.getElementById("davinciTitle");
  const turnInfoEl = document.getElementById("davinciTurnInfo");
  const opponentHandEl = document.getElementById("davinciOpponentHand");
  const opponentCountEl = document.getElementById("davinciOpponentCount");
  const promptEl = document.getElementById("davinciPrompt");
  const promptHintEl = document.getElementById("davinciPromptHint");
  const actionsEl = document.getElementById("davinciActions");
  const resultEl = document.getElementById("davinciResult");
  const humanHandEl = document.getElementById("davinciHumanHand");
  const humanCountEl = document.getElementById("davinciHumanCount");
  const newGameEl = document.getElementById("davinciNewGame");
  const backDifficultyEl = document.getElementById("backDavinciDifficulty");
  const showRulesEl = document.getElementById("davinciShowRules");
  const hideRulesEl = document.getElementById("davinciHideRules");
  const sidebarMainEl = document.getElementById("davinciSidebarMain");
  const sidebarRulesEl = document.getElementById("davinciSidebarRules");
  const turnEl = document.getElementById("davinciTurn");
  const hitsEl = document.getElementById("davinciHits");
  const blackPoolEl = document.getElementById("davinciBlackPool");
  const whitePoolEl = document.getElementById("davinciWhitePool");
  const blackDrawEl = document.getElementById("davinciBlackDraw");
  const whiteDrawEl = document.getElementById("davinciWhiteDraw");
  const engineEl = document.getElementById("davinciEngine");
  const historyEl = document.getElementById("davinciHistory");

  let game = null;
  let busy = false;
  let gameToken = 0;
  let selectedDifficulty = "hard";
  let selectedPosition = null;

  function showRules(show) {
    sidebarMainEl.hidden = show;
    sidebarRulesEl.hidden = !show;
    if (show) sidebarRulesEl.scrollTop = 0;
  }

  async function loadInfo() {
    try {
      const info = await api("/api/davinci/info");
      for (const button of difficultyButtons) {
        const difficulty = button.dataset.davinciDifficulty;
        const config = info.difficulties?.[difficulty];
        if (!config) continue;
        const detail = button.querySelector("span");
        if (detail) {
          detail.textContent = `${config.description} · ${config.engine_label}`;
        }
      }
    } catch (error) {
      console.warn("无法读取达芬奇密码模型信息", error);
    }
  }

  function valueLabel(value) {
    return value === 12 ? "—" : String(value);
  }

  function guessValuesForPosition(data, position) {
    const option = (data.actions.guesses || []).find(
      (item) => item.position === position,
    );
    return option ? option.values : [];
  }

  function createCard(card, options = {}) {
    const {guessable = false, selected = false, label = ""} = options;
    const cardEl = document.createElement(guessable ? "button" : "div");
    cardEl.className = `code-card ${card.color}`;
    if (guessable) {
      cardEl.type = "button";
      cardEl.classList.add("guessable");
    }
    if (selected) cardEl.classList.add("selected");
    if (card.revealed) cardEl.classList.add("revealed");

    const newEl = document.createElement("span");
    newEl.className = "card-new";
    newEl.textContent = card.is_new ? "New" : "";

    const cardValueEl = document.createElement("strong");
    cardValueEl.className = "card-value";
    cardValueEl.textContent = card.value_label ?? "?";

    const metaEl = document.createElement("span");
    metaEl.className = "card-meta";
    metaEl.textContent = label;

    cardEl.append(newEl, cardValueEl, metaEl);
    return cardEl;
  }

  function renderOpponent(data) {
    opponentHandEl.innerHTML = "";
    const legalPositions = new Set(
      (data.actions.guesses || []).map((item) => item.position),
    );
    for (const card of data.opponent_hand) {
      const guessable = legalPositions.has(card.position) && !busy;
      const cardEl = createCard(card, {
        guessable,
        selected: selectedPosition === card.position,
        label: `第${card.position + 1}张牌`,
      });
      if (guessable) {
        cardEl.setAttribute("aria-label", `选择电脑第 ${card.position + 1} 张暗牌`);
        cardEl.addEventListener("click", () => {
          selectedPosition = card.position;
          render(data);
        });
      }
      opponentHandEl.appendChild(cardEl);
    }
    if (!data.opponent_hand.length) {
      opponentHandEl.textContent = "等待双方取得起始牌";
    }
    const hidden = data.opponent_hand.filter((card) => !card.revealed).length;
    opponentCountEl.textContent = `还有 ${hidden} 张暗牌`;
  }

  function renderHuman(data) {
    humanHandEl.innerHTML = "";
    humanHandEl.classList.toggle("has-pending", Boolean(data.pending_card));
    const sequenceEl = document.createElement("div");
    sequenceEl.className = "hand-sequence";
    const legalGaps = new Set(data.actions.placement_gaps || []);
    for (let gap = 0; gap <= data.human_hand.length; gap++) {
      if (legalGaps.has(gap) && !busy) {
        const gapEl = document.createElement("button");
        gapEl.className = "gap-button";
        gapEl.type = "button";
        gapEl.textContent = "+";
        gapEl.title = `插入到位置 ${gap + 1}`;
        gapEl.setAttribute("aria-label", `把摸到的牌插入到位置 ${gap + 1}`);
        gapEl.addEventListener("click", () => sendAction({action: "place", gap}));
        sequenceEl.appendChild(gapEl);
      }
      if (gap < data.human_hand.length) {
        const card = data.human_hand[gap];
        sequenceEl.appendChild(
          createCard(card, {label: `第${card.position + 1}张牌`}),
        );
      }
    }
    humanHandEl.appendChild(sequenceEl);
    if (data.pending_card) {
      const pendingEl = document.createElement("div");
      pendingEl.className = "pending-slot";
      pendingEl.appendChild(createCard(data.pending_card, {label: "待插入"}));
      humanHandEl.appendChild(pendingEl);
    }
    if (!data.human_hand.length && !legalGaps.size && !data.pending_card) {
      sequenceEl.textContent = "你的牌列尚未建立";
    }
    const hidden = data.human_hand.filter((card) => !card.revealed).length
      + Number(Boolean(data.pending_card && !data.pending_card.revealed));
    humanCountEl.textContent = `还有 ${hidden} 张暗牌`;
  }

  function renderActions(data) {
    actionsEl.innerHTML = "";
    blackDrawEl.innerHTML = "";
    whiteDrawEl.innerHTML = "";
    if (busy) {
      const thinkingEl = document.createElement("button");
      thinkingEl.type = "button";
      thinkingEl.disabled = true;
      thinkingEl.textContent = "电脑正在行动...";
      actionsEl.appendChild(thinkingEl);
      return;
    }

    if (data.notice) {
      const acknowledgeEl = document.createElement("button");
      acknowledgeEl.type = "button";
      acknowledgeEl.className = "primary";
      acknowledgeEl.textContent = data.terminal ? "查看对局结果" : "查看完毕，轮到我";
      acknowledgeEl.addEventListener("click", () => sendAction({action: "ack"}));
      actionsEl.appendChild(acknowledgeEl);
      return;
    }
    if (data.terminal) return;

    for (const color of data.actions.draw_colors || []) {
      const drawEl = document.createElement("button");
      drawEl.type = "button";
      drawEl.className = color === "black" ? "draw-black" : "";
      drawEl.textContent = `摸${color === "black" ? "黑" : "白"}牌`;
      drawEl.addEventListener("click", () => sendAction({action: "draw", color}));
      (color === "black" ? blackDrawEl : whiteDrawEl).appendChild(drawEl);
    }

    if (data.actions.can_stop) {
      const stopEl = document.createElement("button");
      stopEl.type = "button";
      stopEl.className = "primary";
      stopEl.textContent = "停手并保存摸牌";
      stopEl.addEventListener("click", () => sendAction({action: "stop"}));
      actionsEl.appendChild(stopEl);
    }

    const values = selectedPosition === null
      ? []
      : guessValuesForPosition(data, selectedPosition);
    if (values.length) {
      const valuesEl = document.createElement("div");
      valuesEl.className = "guess-values";
      for (const value of values) {
        const valueEl = document.createElement("button");
        valueEl.type = "button";
        valueEl.className = `guess-value${value === 12 ? " dash" : ""}`;
        valueEl.textContent = valueLabel(value);
        valueEl.title = `猜测为 ${valueLabel(value)}`;
        valueEl.addEventListener("click", () => sendAction({
          action: "guess",
          position: selectedPosition,
          value,
        }));
        valuesEl.appendChild(valueEl);
      }
      actionsEl.appendChild(valuesEl);
    }
  }

  function renderHistory(data) {
    historyEl.innerHTML = "";
    for (const event of data.history || []) {
      const item = document.createElement("div");
      item.textContent = `第 ${event.turn} 回合 · ${event.text}`;
      if (event.correct) item.className = "history-result";
      historyEl.appendChild(item);
    }
    if (!data.history?.length) {
      historyEl.textContent = "对局开始后，公开行动会记录在这里。";
    }
    historyEl.scrollTop = historyEl.scrollHeight;
  }

  function render(data) {
    game = data;
    sessionStorage.setItem("davinci_session", data.session_id);
    selectedDifficulty = data.difficulty;

    const legalPositions = new Set(
      (data.actions.guesses || []).map((item) => item.position),
    );
    if (selectedPosition !== null && !legalPositions.has(selectedPosition)) {
      selectedPosition = null;
    }

    titleEl.textContent = `达芬奇密码（${data.difficulty_label}）`;
    turnInfoEl.textContent = `${data.human_first ? "你先手" : "电脑先手"} · ${data.engine_label}`;
    turnEl.textContent = data.turn;
    hitsEl.textContent = data.correct_this_turn;
    blackPoolEl.textContent = data.pools.black;
    whitePoolEl.textContent = data.pools.white;
    engineEl.textContent = data.model_path
      ? `${data.engine_label}${Number.isInteger(data.model_update) ? ` · update ${data.model_update}` : ""}`
      : data.engine_label;

    const hasGuesses = (data.actions.guesses || []).length > 0;
    if (busy) {
      promptEl.textContent = "电脑正在行动...";
      promptHintEl.textContent = "请稍候";
    } else if (data.notice) {
      promptEl.textContent = data.notice.lines.join("\n");
      promptHintEl.textContent = data.notice.title;
    } else if (hasGuesses && selectedPosition === null) {
      promptEl.textContent = data.prompt;
      promptHintEl.textContent = "先点击电脑的一张暗牌，再选择要猜的数字";
    } else if (hasGuesses) {
      promptEl.textContent = data.prompt;
      promptHintEl.textContent = `已选择第 ${selectedPosition + 1} 张，请选择猜测数字`;
    } else if ((data.actions.placement_gaps || []).length) {
      promptEl.textContent = data.prompt;
      promptHintEl.textContent = "点击你的牌列中的“+”完成插入";
    } else if ((data.actions.draw_colors || []).length) {
      promptEl.textContent = data.prompt;
      promptHintEl.textContent = "抽牌按钮位于右侧对应颜色牌堆的下方";
    } else {
      promptEl.textContent = data.prompt;
      promptHintEl.textContent = "请按提示完成当前操作";
    }

    resultEl.textContent = data.terminal && !data.notice
      ? (data.winner === "human" ? "破解成功，你赢了！" : "密码全部暴露，电脑获胜")
      : "";

    renderOpponent(data);
    renderHuman(data);
    renderActions(data);
    renderHistory(data);
  }

  async function newGame() {
    const token = ++gameToken;
    busy = true;
    selectedPosition = null;
    showRules(false);
    showView("davinciGame");
    promptEl.textContent = "正在准备牌堆...";
    resultEl.textContent = "";
    try {
      const data = await api("/api/davinci/games", {
        method: "POST",
        body: JSON.stringify({difficulty: selectedDifficulty}),
      });
      if (token !== gameToken) return;
      busy = false;
      render(data);
    } catch (error) {
      if (token !== gameToken) return;
      busy = false;
      promptEl.textContent = error.message;
    }
  }

  async function sendAction(payload) {
    if (!game || busy || (game.terminal && payload.action !== "ack")) return;
    const token = gameToken;
    busy = true;
    render(game);
    try {
      const data = await api(`/api/davinci/games/${game.session_id}/action`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (token !== gameToken) return;
      busy = false;
      selectedPosition = null;
      render(data);
    } catch (error) {
      if (token !== gameToken) return;
      busy = false;
      render(game);
      promptEl.textContent = error.message;
    }
  }

  function leaveGame(nextView) {
    ++gameToken;
    busy = false;
    selectedPosition = null;
    showRules(false);
    showView(nextView);
  }

  backHomeEl.addEventListener("click", () => leaveGame("hub"));
  backDifficultyEl.addEventListener(
    "click",
    () => leaveGame("davinciDifficulty"),
  );
  showRulesEl.addEventListener("click", () => showRules(true));
  hideRulesEl.addEventListener("click", () => showRules(false));
  for (const button of difficultyButtons) {
    button.addEventListener("click", () => {
      selectedDifficulty = button.dataset.davinciDifficulty || "hard";
      newGame().catch((error) => {
        promptEl.textContent = error.message;
      });
    });
  }
  newGameEl.addEventListener("click", () => {
    newGame().catch((error) => {
      promptEl.textContent = error.message;
    });
  });

  return {
    loadInfo,
    open: () => showView("davinciDifficulty"),
  };
}
