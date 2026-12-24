"""
Nova Astro 动态海事识别后端服务（基于 Starlette + Uvicorn）。
"""

from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
NOVA_DIST = Path(__file__).resolve().parent / "dist"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from web_dimension.server import api_inspect, api_samples

app = Starlette(
    routes=[
        Route("/api/samples", api_samples, methods=["GET"]),
        Route("/api/inspect", api_inspect, methods=["POST"]),
        Mount("/", app=StaticFiles(directory=str(NOVA_DIST), html=True), name="static"),
    ]
)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    print(f"正在启动 琼州智眸 (Nova Astro + 字节系字体动态版): http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
