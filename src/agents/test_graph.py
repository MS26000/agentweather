"""Focused checks for agent call log persistence."""
import pandas as pd

from src.agents.graph import PROMPT_MAX, RESPONSE_MAX, prepare_call_log


def test_call_log_text_limits():
    fr = prepare_call_log(pd.DataFrame({
        "called_at": ["2026-12-26T01:00:00Z"],
        "attempt": [1],
        "latency_ms": [10],
        "prompt": ["x" * (PROMPT_MAX + 10)],
        "response": ["y" * (RESPONSE_MAX + 10)],
    }))

    assert len(fr.loc[0, "prompt"]) == PROMPT_MAX
    assert len(fr.loc[0, "response"]) == RESPONSE_MAX
