"""Launch REST API (8000) and WebSocket (8001) together."""

from __future__ import annotations

import multiprocessing
import sys


def _run_rest() -> None:
    import uvicorn

    uvicorn.run(
        "app.api.rest:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


def _run_ws() -> None:
    import uvicorn

    uvicorn.run(
        "app.websocket.server:app",
        host="0.0.0.0",
        port=8001,
        log_level="info",
    )


def main() -> None:
    p_rest = multiprocessing.Process(target=_run_rest, name="rest-8000")
    p_ws = multiprocessing.Process(target=_run_ws, name="ws-8001")
    p_rest.start()
    p_ws.start()
    p_rest.join()
    p_ws.join()


if __name__ == "__main__":
    if sys.platform == "win32":
        multiprocessing.freeze_support()
    main()
