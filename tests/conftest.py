"""
Shared fixtures used across the test suite.

Design principles:
- All external I/O (LLM calls, market data APIs, ChromaDB embeddings) is mocked
  so tests are fast, deterministic, and runnable offline.
- The mock_llm fixture returns a configurable fake LLM whose .invoke() output can
  be controlled per-test via mock_llm.invoke.return_value.
"""
import chromadb
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Minimal config used by every component that accepts a ``config`` dict
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return {
        "results_dir": "./results",
        "llm_provider": "openai",
        "deep_think_llm": "gpt-4o",
        "quick_think_llm": "gpt-4o-mini",
        "backend_url": "https://api.openai.com/v1",
        "max_debate_rounds": 2,
        "max_risk_discuss_rounds": 1,
        "max_recur_limit": 100,
        "online_tools": False,
        "data_cache_dir": "./data_cache",
    }


# ---------------------------------------------------------------------------
# Mock LLM — avoids any real API calls; .invoke() returns a MagicMock whose
# .content attribute callers can customise with mock_llm.invoke.return_value
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm():
    llm = MagicMock()
    response = MagicMock()
    response.content = "BUY"
    llm.invoke.return_value = response
    return llm


# ---------------------------------------------------------------------------
# In-memory ChromaDB — no disk I/O, automatically reset between tests
# ---------------------------------------------------------------------------

@pytest.fixture
def chroma_client():
    client = chromadb.Client(chromadb.config.Settings(allow_reset=True))
    yield client
    client.reset()


# ---------------------------------------------------------------------------
# Fake embedding function — returns a deterministic 1536-dim float vector
# without calling OpenAI
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_embedding():
    """Returns a callable that produces a deterministic 1536-dim embedding."""
    def _embed(text: str):
        # Deterministic: hash the text and spread across 1536 dims
        base = float(hash(text) % 1000) / 1000.0
        return [base + i * 0.0001 for i in range(1536)]
    return _embed
