"""Wizard fields for model-dependent settings say they may be ignored.

Contract: provider-protocol:get_info:MUST:7
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from amplifier_module_provider_github_copilot.provider import GitHubCopilotProvider


@pytest.mark.parametrize("field_id", ["enable_long_context", "reasoning_effort"])
def test_model_dependent_fields_are_labelled_as_such(field_id: str) -> None:
    fields = {f.id: f for f in GitHubCopilotProvider(client=MagicMock()).get_info().config_fields}

    prompt = fields[field_id].prompt or ""
    assert "ignored if the selected model doesn't support it" in prompt
    assert fields[field_id].show_when is None
