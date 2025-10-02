"""Tests for the FinanceAgent high-level orchestration."""

from app.core.agent import FinanceAgent


def test_agent_returns_answer():
    """Ensure the agent returns an answer string and sources list."""
    agent = FinanceAgent()
    answer, sources = agent.answer_query("What is the revenue growth?", top_k=2)
    assert isinstance(answer, str)
    assert isinstance(sources, list)