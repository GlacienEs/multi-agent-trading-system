"""
Tests for src/memory.py — FinancialSituationMemory.

The OpenAI embedding API is patched with a deterministic fake so tests run
offline without an API key.  ChromaDB runs in-memory (no disk I/O).
"""
import pytest
from unittest.mock import MagicMock, patch

from src.memory import FinancialSituationMemory


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def memory(config, fake_embedding):
    """Return a FinancialSituationMemory instance with a mocked OpenAI client.

    Each invocation gets a unique collection name to avoid ChromaDB conflicts
    when tests run in parallel or when the in-memory store persists across tests.
    """
    import uuid

    with patch("src.memory.OpenAI") as mock_openai_cls:
        instance = mock_openai_cls.return_value

        def fake_create(model, input):
            resp = MagicMock()
            resp.data = [MagicMock(embedding=fake_embedding(input))]
            return resp

        instance.embeddings.create.side_effect = fake_create
        unique_name = f"test_memory_{uuid.uuid4().hex}"
        mem = FinancialSituationMemory(unique_name, config)
        yield mem


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestFinancialSituationMemoryInit:
    def test_collection_starts_empty(self, memory):
        assert memory.situation_collection.count() == 0

    def test_collection_name_is_set(self, memory):
        assert memory.situation_collection.name.startswith("test_memory_")


# ---------------------------------------------------------------------------
# get_embedding
# ---------------------------------------------------------------------------

class TestGetEmbedding:
    def test_returns_a_list(self, memory):
        embedding = memory.get_embedding("stock market crash")
        assert isinstance(embedding, list)

    def test_returns_float_values(self, memory):
        embedding = memory.get_embedding("earnings beat")
        assert all(isinstance(v, float) for v in embedding)

    def test_same_text_returns_same_embedding(self, memory):
        e1 = memory.get_embedding("consistent text")
        e2 = memory.get_embedding("consistent text")
        assert e1 == e2

    def test_different_texts_return_different_embeddings(self, memory):
        e1 = memory.get_embedding("text A")
        e2 = memory.get_embedding("text B")
        assert e1 != e2


# ---------------------------------------------------------------------------
# add_situations
# ---------------------------------------------------------------------------

class TestAddSituations:
    def test_empty_list_does_not_raise_and_does_not_add(self, memory):
        memory.add_situations([])
        assert memory.situation_collection.count() == 0

    def test_single_situation_is_stored(self, memory):
        memory.add_situations([("Market is bullish", "Buy tech stocks")])
        assert memory.situation_collection.count() == 1

    def test_multiple_situations_are_all_stored(self, memory):
        situations = [
            ("Bull market conditions", "Go long"),
            ("Bear market conditions", "Short or cash"),
            ("Sideways market", "Hold and wait"),
        ]
        memory.add_situations(situations)
        assert memory.situation_collection.count() == 3

    def test_calling_add_twice_accumulates_entries(self, memory):
        memory.add_situations([("Situation A", "Advice A")])
        memory.add_situations([("Situation B", "Advice B")])
        assert memory.situation_collection.count() == 2

    def test_ids_are_unique_across_two_add_calls(self, memory):
        memory.add_situations([("Situation A", "Advice A")])
        # Second add should offset IDs so there's no collision
        memory.add_situations([("Situation B", "Advice B")])
        # If IDs collided, chromadb would raise; reaching here means they're unique
        assert memory.situation_collection.count() == 2


# ---------------------------------------------------------------------------
# get_memories
# ---------------------------------------------------------------------------

class TestGetMemories:
    def test_returns_empty_list_when_collection_is_empty(self, memory):
        result = memory.get_memories("any situation query")
        assert result == []

    def test_returns_list_of_recommendation_dicts(self, memory):
        memory.add_situations([("Tech rally driven by AI hype", "Buy NVDA")])
        results = memory.get_memories("AI chip stocks surging")
        assert isinstance(results, list)
        assert len(results) == 1
        assert "recommendation" in results[0]

    def test_recommendation_matches_stored_advice(self, memory):
        memory.add_situations([("Recession fears rising", "Reduce equity exposure")])
        results = memory.get_memories("economic slowdown concerns")
        assert results[0]["recommendation"] == "Reduce equity exposure"

    def test_n_matches_limits_results(self, memory):
        situations = [(f"Situation {i}", f"Advice {i}") for i in range(5)]
        memory.add_situations(situations)
        results = memory.get_memories("query", n_matches=2)
        assert len(results) == 2

    def test_n_matches_capped_at_collection_size(self, memory):
        memory.add_situations([("Only one situation", "Only one advice")])
        # Ask for 10 but only 1 is stored
        results = memory.get_memories("query", n_matches=10)
        assert len(results) == 1

    def test_returns_correct_number_by_default(self, memory):
        memory.add_situations([("S1", "A1"), ("S2", "A2"), ("S3", "A3")])
        # Default n_matches=1
        results = memory.get_memories("query")
        assert len(results) == 1
