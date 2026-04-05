"""
Tests for src/conditional_logic.py — ConditionalLogic routing and create_msg_delete.

LangGraph's tools_condition is patched to give us full control over which branch
gets exercised in should_continue_analyst.
"""
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage

from src.conditional_logic import ConditionalLogic, create_msg_delete


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def logic():
    return ConditionalLogic(max_debate_rounds=2, max_risk_discuss_rounds=1)


def _invest_state(count: int, current_response: str) -> dict:
    """Minimal AgentState with investment_debate_state set."""
    return {
        "messages": [],
        "investment_debate_state": {
            "count": count,
            "current_response": current_response,
            "bull_history": "",
            "bear_history": "",
            "history": "",
            "judge_decision": "",
        },
    }


def _risk_state(count: int, latest_speaker: str) -> dict:
    """Minimal AgentState with risk_debate_state set."""
    return {
        "messages": [],
        "risk_debate_state": {
            "count": count,
            "latest_speaker": latest_speaker,
            "risky_history": "",
            "safe_history": "",
            "neutral_history": "",
            "history": "",
            "current_risky_response": "",
            "current_safe_response": "",
            "current_neutral_response": "",
            "judge_decision": "",
        },
    }


# ---------------------------------------------------------------------------
# should_continue_analyst
# ---------------------------------------------------------------------------

class TestShouldContinueAnalyst:
    def test_routes_to_tools_when_tool_call_present(self, logic):
        state = {"messages": []}
        with patch("src.conditional_logic.tools_condition", return_value="tools"):
            result = logic.should_continue_analyst(state)
        assert result == "tools"

    def test_routes_to_continue_when_no_tool_call(self, logic):
        state = {"messages": []}
        with patch("src.conditional_logic.tools_condition", return_value="__end__"):
            result = logic.should_continue_analyst(state)
        assert result == "continue"

    def test_routes_to_continue_for_any_non_tools_value(self, logic):
        state = {"messages": []}
        with patch("src.conditional_logic.tools_condition", return_value="anything_else"):
            result = logic.should_continue_analyst(state)
        assert result == "continue"


# ---------------------------------------------------------------------------
# should_continue_debate
# ---------------------------------------------------------------------------

class TestShouldContinueDebate:
    def test_routes_to_research_manager_when_max_rounds_reached(self, logic):
        # max_debate_rounds=2 → threshold is count >= 2*2 = 4
        state = _invest_state(count=4, current_response="Bull: strong case.")
        assert logic.should_continue_debate(state) == "Research Manager"

    def test_routes_to_research_manager_when_count_exceeds_max(self, logic):
        state = _invest_state(count=10, current_response="Bear: downside risk.")
        assert logic.should_continue_debate(state) == "Research Manager"

    def test_routes_to_bear_when_last_speaker_was_bull(self, logic):
        # count < 4, current_response starts with "Bull"
        state = _invest_state(count=1, current_response="Bull: optimistic outlook.")
        assert logic.should_continue_debate(state) == "Bear Researcher"

    def test_routes_to_bull_when_last_speaker_was_bear(self, logic):
        state = _invest_state(count=2, current_response="Bear: high valuation risk.")
        assert logic.should_continue_debate(state) == "Bull Researcher"

    def test_single_round_debate_ends_after_two_turns(self):
        logic_single = ConditionalLogic(max_debate_rounds=1)
        state = _invest_state(count=2, current_response="Bull: upside potential.")
        assert logic_single.should_continue_debate(state) == "Research Manager"

    def test_debate_continues_when_count_is_just_below_max(self, logic):
        # threshold=4, count=3 → should continue
        state = _invest_state(count=3, current_response="Bear: slow growth.")
        result = logic.should_continue_debate(state)
        assert result in ("Bull Researcher", "Bear Researcher")


# ---------------------------------------------------------------------------
# should_continue_risk_analysis
# ---------------------------------------------------------------------------

class TestShouldContinueRiskAnalysis:
    def test_routes_to_risk_judge_when_max_rounds_reached(self, logic):
        # max_risk_discuss_rounds=1 → threshold is count >= 3*1 = 3
        state = _risk_state(count=3, latest_speaker="Neutral Analyst")
        assert logic.should_continue_risk_analysis(state) == "Risk Judge"

    def test_routes_to_risk_judge_when_count_exceeds_max(self, logic):
        state = _risk_state(count=99, latest_speaker="Risky Analyst")
        assert logic.should_continue_risk_analysis(state) == "Risk Judge"

    def test_routes_from_risky_to_safe(self, logic):
        state = _risk_state(count=0, latest_speaker="Risky Analyst")
        assert logic.should_continue_risk_analysis(state) == "Safe Analyst"

    def test_routes_from_safe_to_neutral(self, logic):
        state = _risk_state(count=1, latest_speaker="Safe Analyst")
        assert logic.should_continue_risk_analysis(state) == "Neutral Analyst"

    def test_routes_from_neutral_to_risky(self, logic):
        state = _risk_state(count=2, latest_speaker="Neutral Analyst")
        # count=2 < threshold=3, so continues; latest_speaker is not Risky/Safe → Risky
        assert logic.should_continue_risk_analysis(state) == "Risky Analyst"

    def test_unknown_speaker_routes_to_risky(self, logic):
        state = _risk_state(count=0, latest_speaker="Unknown Speaker")
        assert logic.should_continue_risk_analysis(state) == "Risky Analyst"

    def test_two_round_risk_discussion(self):
        logic_two = ConditionalLogic(max_risk_discuss_rounds=2)
        # threshold = 3*2 = 6; count=5 should still continue
        state = _risk_state(count=5, latest_speaker="Risky Analyst")
        assert logic_two.should_continue_risk_analysis(state) == "Safe Analyst"

        # count=6 should route to judge
        state = _risk_state(count=6, latest_speaker="Risky Analyst")
        assert logic_two.should_continue_risk_analysis(state) == "Risk Judge"


# ---------------------------------------------------------------------------
# create_msg_delete
# ---------------------------------------------------------------------------

class TestCreateMsgDelete:
    def _make_state_with_messages(self):
        msg1 = HumanMessage(content="Hello", id="msg-1")
        msg2 = AIMessage(content="World", id="msg-2")
        return {"messages": [msg1, msg2]}

    def test_output_contains_remove_message_for_each_existing_message(self):
        from langchain_core.messages import RemoveMessage

        delete_fn = create_msg_delete()
        state = self._make_state_with_messages()
        result = delete_fn(state)

        remove_msgs = [m for m in result["messages"] if isinstance(m, RemoveMessage)]
        assert len(remove_msgs) == 2

    def test_output_appends_continue_human_message(self):
        delete_fn = create_msg_delete()
        state = self._make_state_with_messages()
        result = delete_fn(state)

        human_msgs = [m for m in result["messages"] if isinstance(m, HumanMessage)]
        assert any(m.content == "Continue" for m in human_msgs)

    def test_empty_message_list_returns_only_continue(self):
        delete_fn = create_msg_delete()
        state = {"messages": []}
        result = delete_fn(state)

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], HumanMessage)
        assert result["messages"][0].content == "Continue"

    def test_each_call_returns_fresh_list(self):
        delete_fn = create_msg_delete()
        state = self._make_state_with_messages()
        result1 = delete_fn(state)
        result2 = delete_fn(state)
        assert result1["messages"] is not result2["messages"]
