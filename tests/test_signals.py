"""
Tests for src/signals.py — SignalProcessor and Reflector classes.

All LLM calls are replaced with mock_llm so no API keys are required.
"""
import pytest
from unittest.mock import MagicMock, call

from src.signals import SignalProcessor, Reflector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_processor(llm_response: str) -> SignalProcessor:
    """Return a SignalProcessor whose LLM always returns ``llm_response``."""
    llm = MagicMock()
    resp = MagicMock()
    resp.content = llm_response
    llm.invoke.return_value = resp
    return SignalProcessor(llm)


# ---------------------------------------------------------------------------
# SignalProcessor.process_signal — happy paths
# ---------------------------------------------------------------------------

class TestSignalProcessorValidSignals:
    def test_returns_buy(self):
        sp = _make_processor("BUY")
        assert sp.process_signal("The market looks bullish.") == "BUY"

    def test_returns_sell(self):
        sp = _make_processor("SELL")
        assert sp.process_signal("Risk is too high.") == "SELL"

    def test_returns_hold(self):
        sp = _make_processor("HOLD")
        assert sp.process_signal("Unclear outlook.") == "HOLD"

    def test_strips_leading_trailing_whitespace_from_llm_output(self):
        sp = _make_processor("  BUY  ")
        assert sp.process_signal("Some report text.") == "BUY"

    def test_upcases_lowercase_llm_output(self):
        sp = _make_processor("buy")
        assert sp.process_signal("Some report text.") == "BUY"

    def test_upcases_mixed_case_llm_output(self):
        sp = _make_processor("Sell")
        assert sp.process_signal("Some report text.") == "SELL"


# ---------------------------------------------------------------------------
# SignalProcessor.process_signal — error / edge cases
# ---------------------------------------------------------------------------

class TestSignalProcessorInvalidSignals:
    def test_returns_error_for_empty_string(self):
        sp = _make_processor("")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"

    def test_returns_error_for_nonsense_output(self):
        sp = _make_processor("MAYBE")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"

    def test_returns_error_for_compound_signal(self):
        # LLM sometimes outputs "BUY/SELL" — should be rejected
        sp = _make_processor("BUY/SELL")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"

    def test_returns_error_for_partial_match(self):
        # "BUYING" contains "BUY" but is not an exact match
        sp = _make_processor("BUYING")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"

    def test_returns_error_for_whitespace_only_output(self):
        sp = _make_processor("   ")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"

    def test_returns_error_for_number(self):
        sp = _make_processor("1")
        assert sp.process_signal("Any text") == "ERROR_UNPARSABLE_SIGNAL"


# ---------------------------------------------------------------------------
# SignalProcessor — LLM prompt structure
# ---------------------------------------------------------------------------

class TestSignalProcessorPrompt:
    def test_passes_input_text_as_human_message(self):
        llm = MagicMock()
        resp = MagicMock()
        resp.content = "BUY"
        llm.invoke.return_value = resp
        sp = SignalProcessor(llm)

        sp.process_signal("The stock is rising fast.")

        args = llm.invoke.call_args[0][0]  # first positional arg to invoke()
        human_messages = [msg for role, msg in args if role == "human"]
        assert human_messages == ["The stock is rising fast."]

    def test_system_message_mentions_buy_sell_hold(self):
        llm = MagicMock()
        resp = MagicMock()
        resp.content = "HOLD"
        llm.invoke.return_value = resp
        sp = SignalProcessor(llm)

        sp.process_signal("Flat market conditions.")

        args = llm.invoke.call_args[0][0]
        system_messages = [msg for role, msg in args if role == "system"]
        assert any("BUY" in m and "SELL" in m and "HOLD" in m for m in system_messages)


# ---------------------------------------------------------------------------
# Reflector.reflect
# ---------------------------------------------------------------------------

class TestReflector:
    def _make_state(self):
        return {
            "market_report": "Market up 2%",
            "sentiment_report": "Positive sentiment",
            "news_report": "No major news",
            "fundamentals_report": "Strong earnings",
            "investment_debate_state": {"bull_history": "Bull argument here"},
            "trader_investment_plan": "Buy 100 shares",
            "final_trade_decision": "BUY",
        }

    def test_reflect_calls_llm_once(self, mock_llm):
        mock_llm.invoke.return_value.content = "Lesson: follow the trend."
        memory = MagicMock()
        reflector = Reflector(mock_llm)
        state = self._make_state()

        reflector.reflect(state, 1000, memory, lambda s: s["trader_investment_plan"])

        mock_llm.invoke.assert_called_once()

    def test_reflect_stores_lesson_in_memory(self, mock_llm):
        lesson = "When fundamentals are strong, hold for 5 days."
        mock_llm.invoke.return_value.content = lesson
        memory = MagicMock()
        reflector = Reflector(mock_llm)
        state = self._make_state()

        reflector.reflect(state, 500, memory, lambda s: s["final_trade_decision"])

        memory.add_situations.assert_called_once()
        stored_situation, stored_lesson = memory.add_situations.call_args[0][0][0]
        assert stored_lesson == lesson

    def test_reflect_includes_returns_in_prompt(self, mock_llm):
        mock_llm.invoke.return_value.content = "Some lesson"
        memory = MagicMock()
        reflector = Reflector(mock_llm)
        state = self._make_state()

        reflector.reflect(state, -250, memory, lambda s: s["market_report"])

        prompt_passed = mock_llm.invoke.call_args[0][0]
        assert "-250" in prompt_passed

    def test_reflect_includes_all_reports_in_situation(self, mock_llm):
        mock_llm.invoke.return_value.content = "Some lesson"
        memory = MagicMock()
        reflector = Reflector(mock_llm)
        state = self._make_state()

        reflector.reflect(state, 100, memory, lambda s: s["market_report"])

        stored_situation, _ = memory.add_situations.call_args[0][0][0]
        assert "Market up 2%" in stored_situation
        assert "Positive sentiment" in stored_situation
        assert "No major news" in stored_situation
        assert "Strong earnings" in stored_situation
