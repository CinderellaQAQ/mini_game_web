import {setupDavinci} from "/static/davinci.js?v=20260906-4";
import {setupOthello} from "/static/othello.js?v=20260906-4";
import {setupTetris} from "/static/tetris.js?v=20260906-4";


const views = {
  hub: document.getElementById("hubView"),
  othelloDifficulty: document.getElementById("difficultyView"),
  davinciDifficulty: document.getElementById("davinciDifficultyView"),
  tetrisDifficulty: document.getElementById("tetrisDifficultyView"),
  othelloGame: document.getElementById("gameView"),
  davinciGame: document.getElementById("davinciGameView"),
  tetrisGame: document.getElementById("tetrisGameView"),
};


function showView(name) {
  for (const [viewName, element] of Object.entries(views)) {
    element.hidden = viewName !== name;
  }
}


async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.detail || `请求失败（${response.status}）`);
  }
  return response.json();
}


function delay(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}


const shared = {api, delay, showView};
const othello = setupOthello(shared);
const davinci = setupDavinci(shared);
const tetris = setupTetris(shared);

document.getElementById("openOthello").addEventListener("click", othello.open);
document.getElementById("openDavinci").addEventListener("click", davinci.open);
document.getElementById("openTetris").addEventListener("click", tetris.open);

othello.loadInfo();
davinci.loadInfo();
tetris.loadInfo();
showView("hub");
