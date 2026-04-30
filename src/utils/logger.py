"""Loguru-based logging utilities for UEIP."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from loguru import logger

from src.utils.config_loader import load_config

PIPELINE_LEVEL = 25


class InterceptHandler(logging.Handler):
    """Redirect standard logging records to Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """Forward the standard library log record to Loguru."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        get_logger(record.name).opt(depth=6, exception=record.exc_info).log(
            level,
            record.getMessage(),
        )


def setup_logging(level: str = "INFO") -> None:
    """Configure Loguru handlers from YAML logging configuration."""
    Path("logs").mkdir(exist_ok=True)
    logger.remove()
    if "PIPELINE" not in logger._core.levels:
        logger.level("PIPELINE", no=PIPELINE_LEVEL, color="<cyan>")

    logging_config = load_config("configs/logging_config.yaml")
    handlers = logging_config.get("handlers", {})
    for handler_name in ("console", "file", "json_file"):
        handler = handlers.get(handler_name, {})
        sink = handler.get("sink")
        if sink == "sys.stdout":
            sink = sys.stdout
        logger.add(
            sink,
            level=handler.get("level", level),
            colorize=bool(handler.get("colorize", False)),
            format=handler.get("format"),
            rotation=handler.get("rotation"),
            retention=handler.get("retention"),
            compression=handler.get("compression"),
            enqueue=bool(handler.get("enqueue", False)),
            serialize=bool(handler.get("serialize", False)),
        )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for logger_name in logging.root.manager.loggerDict:
        current_logger = logging.getLogger(logger_name)
        current_logger.handlers = [InterceptHandler()]
        current_logger.propagate = False


def get_logger(name: str):
    """Return a Loguru logger bound with a component name."""
    return logger.bind(name=name)
