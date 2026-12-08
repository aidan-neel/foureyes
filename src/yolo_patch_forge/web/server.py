"""Entrypoint: `python -m yolo_patch_forge.web.server` serves the web API with uvicorn."""

from __future__ import annotations

import logging

import uvicorn

from yolo_patch_forge.web.app import WebSettings, create_app

# A render in flight would otherwise hold shutdown open.
GRACEFUL_SHUTDOWN_SECONDS = 5


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = WebSettings()
    uvicorn.run(
        create_app(settings),
        host=settings.web_host,
        port=settings.web_port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )


if __name__ == "__main__":
    main()
