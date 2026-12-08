"""Runtime environment helpers shared by the package root and the SDK membrane."""

from __future__ import annotations

import sys

__all__ = ["is_pytest_running"]


def is_pytest_running() -> bool:
    """Check if pytest is currently executing as the test runner.

    Used as a guard in test-only SDK bypass logic. Centralised here
    (single source of truth) so both __init__.py and sdk_adapter/_imports.py
    share the same implementation.

    Note: Test-only convenience bypass — NOT a security boundary.
    An adversary can bypass this by importing pytest before setting
    SKIP_SDK_CHECK. Guards against accidental misuse only.
    """
    return "pytest" in sys.modules
