from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mini_game_web.davinci import create_davinci_router
from mini_game_web.othello import create_othello_router
from mini_game_web.tetris import create_tetris_router


def create_app(
    othello_model_path: str | Path,
    othello_device: str = "cpu",
    *,
    davinci_easy_model: str | Path | None = None,
    davinci_hard_model: str | Path | None = None,
    davinci_device: str = "cpu",
    tetris_player_model: str | Path | None = None,
    tetris_dealer_bag_model: str | Path | None = None,
    tetris_dealer_unrestricted_model: str | Path | None = None,
    tetris_device: str = "cpu",
) -> FastAPI:
    """Assemble the shared WebUI and the independent game routers."""

    static_dir = Path(__file__).with_name("static")
    app = FastAPI(title="Mini Game Web", version="0.3.0")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.middleware("http")
    async def disable_browser_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(
            static_dir / "index.html",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    app.include_router(
        create_othello_router(
            model_path=othello_model_path,
            device=othello_device,
        )
    )
    app.include_router(
        create_davinci_router(
            easy_model=davinci_easy_model,
            hard_model=davinci_hard_model,
            device=davinci_device,
        )
    )
    app.include_router(
        create_tetris_router(
            player_model=tetris_player_model,
            dealer_bag_model=tetris_dealer_bag_model,
            dealer_unrestricted_model=tetris_dealer_unrestricted_model,
            device=tetris_device,
        )
    )
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the mini game WebUI.")
    parser.add_argument(
        "--othello-model",
        "--model",
        dest="othello_model",
        required=True,
        help="Path to an exported Othello inference model.",
    )
    parser.add_argument(
        "--othello-device",
        "--device",
        dest="othello_device",
        default="cuda",
    )
    parser.add_argument("--davinci-easy-model", default="")
    parser.add_argument("--davinci-hard-model", default="")
    parser.add_argument("--davinci-device", default="cpu")
    parser.add_argument("--tetris-player-model", default="")
    parser.add_argument(
        "--tetris-dealer-bag-model",
        "--tetris-dealer-model",
        dest="tetris_dealer_bag_model",
        default="",
    )
    parser.add_argument("--tetris-dealer-unrestricted-model", default="")
    parser.add_argument("--tetris-device", default="cpu")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(
        othello_model_path=args.othello_model,
        othello_device=args.othello_device,
        davinci_easy_model=args.davinci_easy_model,
        davinci_hard_model=args.davinci_hard_model,
        davinci_device=args.davinci_device,
        tetris_player_model=args.tetris_player_model,
        tetris_dealer_bag_model=args.tetris_dealer_bag_model,
        tetris_dealer_unrestricted_model=args.tetris_dealer_unrestricted_model,
        tetris_device=args.tetris_device,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
