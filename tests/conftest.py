"""Shared pytest fixtures for UEIP tests."""

from __future__ import annotations

import pathlib


def pytest_sessionstart() -> None:
    """Prepare session-level test resources.

    Returns:
        None.
    """
    pathlib.Path("logs").mkdir(exist_ok=True)
