"""
Tests for src/router.py — get_toolkit, create_router_node, route_by_mode,
and get_risk_thresholds.
"""
import pytest
from unittest.mock import patch

from src.router import (
    get_toolkit,
    create_router_node,
    route_by_mode,
    get_risk_thresholds,
    RISK_THRESHOLDS,
)
from src.toolkit_stocks import StocksToolkit
from src.toolkit_forex import ForexToolkit


# ---------------------------------------------------------------------------
# get_toolkit
# ---------------------------------------------------------------------------

class TestGetToolkit:
    def test_returns_stocks_toolkit_for_stocks_mode(self, config):
        toolkit = get_toolkit("stocks", config)
        assert isinstance(toolkit, StocksToolkit)

    def test_returns_forex_toolkit_for_forex_mode(self, config):
        toolkit = get_toolkit("forex", config)
        assert isinstance(toolkit, ForexToolkit)

    def test_raises_for_unknown_mode(self, config):
        with pytest.raises(ValueError, match="Unknown mode"):
            get_toolkit("crypto", config)

    def test_toolkit_stores_config(self, config):
        tk = get_toolkit("stocks", config)
        assert tk.config is config

        tk2 = get_toolkit("forex", config)
        assert tk2.config is config


# ---------------------------------------------------------------------------
# create_router_node
# ---------------------------------------------------------------------------

class TestRouterNode:
    def _state(self, mode="stocks", asset="AAPL", timeframe=None, company=None):
        return {
            "mode": mode,
            "asset": asset,
            "timeframe": timeframe,
            "company_of_interest": company or asset,
            "messages": [],
        }

    def test_returns_mode_unchanged(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="stocks"))
        assert result["mode"] == "stocks"

    def test_returns_forex_mode_unchanged(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="forex", asset="EUR/USD"))
        assert result["mode"] == "forex"

    def test_syncs_asset_to_company_of_interest(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="stocks", asset="MSFT"))
        assert result["company_of_interest"] == "MSFT"
        assert result["asset"] == "MSFT"

    def test_default_timeframe_for_stocks_is_long(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="stocks", timeframe=None))
        assert result["timeframe"] == "long"

    def test_default_timeframe_for_forex_is_swing(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="forex", asset="GBP/USD", timeframe=None))
        assert result["timeframe"] == "swing"

    def test_explicit_timeframe_is_preserved(self, config):
        router = create_router_node(config)
        result = router(self._state(mode="forex", asset="EUR/USD", timeframe="intraday"))
        assert result["timeframe"] == "intraday"

    def test_falls_back_to_stocks_when_mode_missing(self, config):
        router = create_router_node(config)
        state = {"messages": [], "asset": "AAPL"}  # no "mode" key
        result = router(state)
        assert result["mode"] == "stocks"

    def test_uses_company_of_interest_when_asset_missing(self, config):
        router = create_router_node(config)
        state = {"messages": [], "mode": "stocks", "company_of_interest": "TSLA"}
        result = router(state)
        assert result["asset"] == "TSLA"
        assert result["company_of_interest"] == "TSLA"


# ---------------------------------------------------------------------------
# route_by_mode
# ---------------------------------------------------------------------------

class TestRouteByMode:
    def test_stocks_routes_to_market_analyst(self):
        state = {"mode": "stocks", "messages": []}
        assert route_by_mode(state) == "Market Analyst"

    def test_forex_routes_to_market_analyst(self):
        state = {"mode": "forex", "messages": []}
        assert route_by_mode(state) == "Market Analyst"

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            route_by_mode({"mode": "crypto", "messages": []})

    def test_defaults_to_stocks_when_mode_missing(self):
        # Missing "mode" key → defaults to stocks → Market Analyst
        state = {"messages": []}
        assert route_by_mode(state) == "Market Analyst"


# ---------------------------------------------------------------------------
# get_risk_thresholds
# ---------------------------------------------------------------------------

class TestGetRiskThresholds:
    def test_stocks_has_wider_hold_band(self):
        t = get_risk_thresholds("stocks")
        assert t["hold_band_pct"] > get_risk_thresholds("forex")["hold_band_pct"]

    def test_stocks_evaluates_over_5_days(self):
        assert get_risk_thresholds("stocks")["evaluation_days"] == 5

    def test_forex_evaluates_over_1_day(self):
        assert get_risk_thresholds("forex")["evaluation_days"] == 1

    def test_raises_for_unknown_mode(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            get_risk_thresholds("crypto")

    def test_all_modes_have_required_keys(self):
        required = {"hold_band_pct", "evaluation_days"}
        for mode in ("stocks", "forex"):
            t = get_risk_thresholds(mode)
            assert required.issubset(t.keys()), f"Missing keys in '{mode}' thresholds"
