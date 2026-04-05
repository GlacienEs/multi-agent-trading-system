"""
Tests for graph construction and wiring.

We build the StateGraph using the same pattern as the notebook (cell 43), but
replace every agent node with a simple lambda so we don't need a live LLM.
The tests verify structural properties: nodes are registered, the graph
compiles without error, and the entry point is correct.
"""
import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

from src.state import AgentState
from src.conditional_logic import ConditionalLogic, create_msg_delete


# ---------------------------------------------------------------------------
# Helpers: stub node functions that return minimal valid state updates
# ---------------------------------------------------------------------------

def _noop_analyst(output_field):
    """Return a node function that stores a dummy report and terminates the ReAct loop."""
    def node(state):
        # No tool_calls → ConditionalLogic routes to "continue"
        msg = MagicMock()
        msg.tool_calls = []
        return {output_field: f"dummy {output_field}", "messages": state["messages"] + [msg]}
    return node


def _noop_researcher(agent_name):
    def node(state):
        debate = state.get("investment_debate_state", {}).copy()
        debate.setdefault("bull_history", "")
        debate.setdefault("bear_history", "")
        debate.setdefault("history", "")
        debate.setdefault("judge_decision", "")
        debate["count"] = debate.get("count", 0) + 1
        # Alternate the current_response so routing alternates correctly
        debate["current_response"] = f"{agent_name}: argument"
        return {"investment_debate_state": debate}
    return node


def _noop_research_manager(state):
    return {"investment_plan": "dummy plan"}


def _noop_trader(state):
    return {"trader_investment_plan": "dummy trader plan"}


def _noop_risk_debator(agent_name):
    def node(state):
        risk = state.get("risk_debate_state", {}).copy()
        risk.setdefault("risky_history", "")
        risk.setdefault("safe_history", "")
        risk.setdefault("neutral_history", "")
        risk.setdefault("history", "")
        risk.setdefault("judge_decision", "")
        risk.setdefault("current_risky_response", "")
        risk.setdefault("current_safe_response", "")
        risk.setdefault("current_neutral_response", "")
        risk["count"] = risk.get("count", 0) + 1
        risk["latest_speaker"] = agent_name
        return {"risk_debate_state": risk}
    return node


def _noop_risk_judge(state):
    return {"final_trade_decision": "BUY"}


def _noop_tool_node(state):
    return state


# ---------------------------------------------------------------------------
# Graph factory — mirrors cell 43 in the notebook
# ---------------------------------------------------------------------------

def build_workflow(max_debate_rounds=1, max_risk_discuss_rounds=1):
    cond = ConditionalLogic(
        max_debate_rounds=max_debate_rounds,
        max_risk_discuss_rounds=max_risk_discuss_rounds,
    )
    msg_clear = create_msg_delete()

    workflow = StateGraph(AgentState)

    # Analyst nodes
    workflow.add_node("Market Analyst", _noop_analyst("market_report"))
    workflow.add_node("Social Analyst", _noop_analyst("sentiment_report"))
    workflow.add_node("News Analyst", _noop_analyst("news_report"))
    workflow.add_node("Fundamentals Analyst", _noop_analyst("fundamentals_report"))
    workflow.add_node("tools", _noop_tool_node)
    workflow.add_node("Msg Clear", msg_clear)

    # Researcher nodes
    workflow.add_node("Bull Researcher", _noop_researcher("Bull Analyst"))
    workflow.add_node("Bear Researcher", _noop_researcher("Bear Analyst"))
    workflow.add_node("Research Manager", _noop_research_manager)

    # Trader and Risk nodes
    workflow.add_node("Trader", _noop_trader)
    workflow.add_node("Risky Analyst", _noop_risk_debator("Risky Analyst"))
    workflow.add_node("Safe Analyst", _noop_risk_debator("Safe Analyst"))
    workflow.add_node("Neutral Analyst", _noop_risk_debator("Neutral Analyst"))
    workflow.add_node("Risk Judge", _noop_risk_judge)

    # Entry point
    workflow.set_entry_point("Market Analyst")

    # Analyst sequence
    workflow.add_conditional_edges(
        "Market Analyst", cond.should_continue_analyst, {"tools": "tools", "continue": "Msg Clear"}
    )
    workflow.add_edge("tools", "Market Analyst")
    workflow.add_edge("Msg Clear", "Social Analyst")

    workflow.add_conditional_edges(
        "Social Analyst", cond.should_continue_analyst, {"tools": "tools", "continue": "News Analyst"}
    )
    workflow.add_edge("tools", "Social Analyst")

    workflow.add_conditional_edges(
        "News Analyst", cond.should_continue_analyst, {"tools": "tools", "continue": "Fundamentals Analyst"}
    )
    workflow.add_edge("tools", "News Analyst")

    workflow.add_conditional_edges(
        "Fundamentals Analyst", cond.should_continue_analyst, {"tools": "tools", "continue": "Bull Researcher"}
    )
    workflow.add_edge("tools", "Fundamentals Analyst")

    # Research debate loop
    workflow.add_conditional_edges("Bull Researcher", cond.should_continue_debate)
    workflow.add_conditional_edges("Bear Researcher", cond.should_continue_debate)
    workflow.add_edge("Research Manager", "Trader")

    # Risk debate loop
    workflow.add_edge("Trader", "Risky Analyst")
    workflow.add_conditional_edges("Risky Analyst", cond.should_continue_risk_analysis)
    workflow.add_conditional_edges("Safe Analyst", cond.should_continue_risk_analysis)
    workflow.add_conditional_edges("Neutral Analyst", cond.should_continue_risk_analysis)

    workflow.add_edge("Risk Judge", END)

    return workflow


# ---------------------------------------------------------------------------
# Tests: structural integrity
# ---------------------------------------------------------------------------

class TestGraphStructure:
    EXPECTED_NODES = {
        "Market Analyst",
        "Social Analyst",
        "News Analyst",
        "Fundamentals Analyst",
        "tools",
        "Msg Clear",
        "Bull Researcher",
        "Bear Researcher",
        "Research Manager",
        "Trader",
        "Risky Analyst",
        "Safe Analyst",
        "Neutral Analyst",
        "Risk Judge",
    }

    def test_graph_compiles_without_error(self):
        workflow = build_workflow()
        graph = workflow.compile()
        assert graph is not None

    def test_all_expected_nodes_are_registered(self):
        workflow = build_workflow()
        registered = set(workflow.nodes.keys())
        for node in self.EXPECTED_NODES:
            assert node in registered, f"Node '{node}' is missing from the graph"

    def test_no_unexpected_nodes(self):
        workflow = build_workflow()
        registered = set(workflow.nodes.keys())
        # The only extras allowed are the internal __start__ sentinel
        extras = registered - self.EXPECTED_NODES - {"__start__"}
        assert not extras, f"Unexpected nodes found: {extras}"

    def test_entry_point_is_market_analyst(self):
        workflow = build_workflow()
        # Use the builder's edge set (set of (src, dst) tuples) before compilation
        edge_destinations_from_start = [dst for src, dst in workflow.edges if src == "__start__"]
        assert "Market Analyst" in edge_destinations_from_start

    def test_risk_judge_leads_to_end(self):
        workflow = build_workflow()
        edge_destinations_from_risk_judge = [dst for src, dst in workflow.edges if src == "Risk Judge"]
        assert END in edge_destinations_from_risk_judge or "__end__" in edge_destinations_from_risk_judge


# ---------------------------------------------------------------------------
# Tests: compile is idempotent
# ---------------------------------------------------------------------------

class TestGraphCompilation:
    def test_compiling_twice_does_not_raise(self):
        workflow = build_workflow()
        g1 = workflow.compile()
        # Build a fresh workflow to compile again
        workflow2 = build_workflow()
        g2 = workflow2.compile()
        assert g1 is not g2  # distinct objects, both valid

    def test_different_round_configs_both_compile(self):
        w1 = build_workflow(max_debate_rounds=1, max_risk_discuss_rounds=1)
        w2 = build_workflow(max_debate_rounds=3, max_risk_discuss_rounds=2)
        assert w1.compile() is not None
        assert w2.compile() is not None
