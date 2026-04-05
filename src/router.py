"""
Router node and toolkit factory for the dual-mode trading system.

The router sits at the entry point of the graph and decides which set of
analyst prompts and tools to activate based on state["mode"].

Usage in the graph:
    workflow.add_node("Router", create_router_node(stocks_toolkit, forex_toolkit))
    workflow.set_entry_point("Router")
    workflow.add_conditional_edges("Router", route_by_mode, {
        "stocks": "Market Analyst",
        "forex":  "Market Analyst",   # same node name, different toolkit injected
    })
"""
from typing import Callable

from src.state import AgentState
from src.toolkit_base import BaseToolkit
from src.toolkit_stocks import StocksToolkit
from src.toolkit_forex import ForexToolkit


# ---------------------------------------------------------------------------
# Toolkit factory
# ---------------------------------------------------------------------------

def get_toolkit(mode: str, config: dict) -> BaseToolkit:
    """Return the correct toolkit instance for the given mode."""
    if mode == "forex":
        return ForexToolkit(config)
    if mode == "stocks":
        return StocksToolkit(config)
    raise ValueError(
        f"Unknown mode '{mode}'. Expected 'stocks' or 'forex'."
    )


# ---------------------------------------------------------------------------
# Router node
# ---------------------------------------------------------------------------

def create_router_node(config: dict) -> Callable:
    """
    Return a LangGraph node function that:
    1. Reads state["mode"] and state["asset"]
    2. Normalises state["asset"] → state["company_of_interest"] for backward
       compatibility with the rest of the graph
    3. Sets a default timeframe if not provided
    4. Returns the (minimal) state update — routing itself is handled by the
       conditional edge ``route_by_mode``.
    """
    def router_node(state: AgentState) -> dict:
        mode = state.get("mode", "stocks")
        asset = state.get("asset", state.get("company_of_interest", ""))

        # Default timeframes per mode
        default_timeframe = "long" if mode == "stocks" else "swing"
        timeframe = state.get("timeframe") or default_timeframe

        # Keep company_of_interest in sync so legacy agent prompts still work
        return {
            "mode": mode,
            "asset": asset,
            "timeframe": timeframe,
            "company_of_interest": asset,
        }

    return router_node


# ---------------------------------------------------------------------------
# Routing function (used with add_conditional_edges)
# ---------------------------------------------------------------------------

def route_by_mode(state: AgentState) -> str:
    """
    Conditional-edge function: returns the next node name based on mode.

    Both modes share the same analyst node names so we always return
    "Market Analyst".  The toolkit injected into those nodes is what differs.
    This function exists mainly to make routing explicit and testable.
    """
    mode = state.get("mode", "stocks")
    if mode not in ("stocks", "forex"):
        raise ValueError(f"Unknown mode '{mode}'. Expected 'stocks' or 'forex'.")
    # Both pipelines start at Market Analyst — toolkit selection happens at
    # node-creation time (see graph.py).
    return "Market Analyst"


# ---------------------------------------------------------------------------
# Risk management thresholds per mode
# ---------------------------------------------------------------------------

RISK_THRESHOLDS = {
    "stocks": {
        # Performance band considered "neutral" for ground-truth evaluation
        "hold_band_pct": 1.0,        # within ±1 % over 5 days → HOLD is correct
        "evaluation_days": 5,
    },
    "forex": {
        # Forex moves are smaller in % terms; intraday swings are measured tighter
        "hold_band_pct": 0.3,        # within ±0.3 % → HOLD is correct
        "evaluation_days": 1,        # evaluate next-day close for active trading
    },
}


def get_risk_thresholds(mode: str) -> dict:
    """Return performance evaluation thresholds for the given mode."""
    if mode not in RISK_THRESHOLDS:
        raise ValueError(f"Unknown mode '{mode}'.")
    return RISK_THRESHOLDS[mode]
