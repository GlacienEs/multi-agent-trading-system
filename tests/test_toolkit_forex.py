"""
Tests for src/toolkit_forex.py — ForexToolkit and its tool functions.

All external calls (yfinance, Tavily) are mocked so tests run offline.
"""
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.toolkit_forex import (
    ForexToolkit,
    forex_get_price_data,
    forex_get_technical_indicators,
    forex_get_central_bank_news,
    forex_get_economic_calendar,
    forex_get_sentiment,
    forex_get_macro_analysis,
    forex_get_macro_context,
    _to_yf_symbol,
    _currencies,
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_to_yf_symbol_slash_format(self):
        assert _to_yf_symbol("EUR/USD") == "EURUSD=X"

    def test_to_yf_symbol_no_slash(self):
        assert _to_yf_symbol("GBPJPY") == "GBPJPY=X"

    def test_currencies_slash_format(self):
        assert _currencies("EUR/USD") == ("EUR", "USD")

    def test_currencies_compact_format(self):
        assert _currencies("GBPUSD") == ("GBP", "USD")

    def test_currencies_are_uppercased(self):
        base, quote = _currencies("eur/usd")
        assert base == "EUR"
        assert quote == "USD"


# ---------------------------------------------------------------------------
# forex_get_price_data
# ---------------------------------------------------------------------------

class TestForexGetPriceData:
    def _fake_df(self):
        return pd.DataFrame(
            {"Open": [1.08], "High": [1.09], "Low": [1.07], "Close": [1.085], "Volume": [0]},
            index=pd.to_datetime(["2024-01-02"]),
        )

    def test_returns_csv_on_valid_pair(self):
        with patch("src.toolkit_forex.yf.Ticker") as mock_cls:
            mock_cls.return_value.history.return_value = self._fake_df()
            result = forex_get_price_data.invoke(
                {"pair": "EUR/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert "Open" in result
        assert "1.08" in result

    def test_converts_pair_to_yf_symbol(self):
        with patch("src.toolkit_forex.yf.Ticker") as mock_cls:
            mock_cls.return_value.history.return_value = self._fake_df()
            forex_get_price_data.invoke(
                {"pair": "GBP/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
            mock_cls.assert_called_once_with("GBPUSD=X")

    def test_returns_no_data_message_for_empty_df(self):
        with patch("src.toolkit_forex.yf.Ticker") as mock_cls:
            mock_cls.return_value.history.return_value = pd.DataFrame()
            result = forex_get_price_data.invoke(
                {"pair": "EUR/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert "No data found" in result
        assert "EUR/USD" in result

    def test_returns_error_on_exception(self):
        with patch("src.toolkit_forex.yf.Ticker") as mock_cls:
            mock_cls.return_value.history.side_effect = RuntimeError("timeout")
            result = forex_get_price_data.invoke(
                {"pair": "EUR/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result.startswith("Error fetching forex price data:")


# ---------------------------------------------------------------------------
# forex_get_technical_indicators
# ---------------------------------------------------------------------------

class TestForexGetTechnicalIndicators:
    def _fake_ohlcv(self):
        return pd.DataFrame(
            {
                "Open": [1.08] * 60,
                "High": [1.09] * 60,
                "Low": [1.07] * 60,
                "Close": [1.085] * 60,
                "Volume": [0] * 60,
            },
            index=pd.date_range("2023-10-01", periods=60),
        )

    def test_returns_csv_on_valid_pair(self):
        fake_df = self._fake_ohlcv()
        with patch("src.toolkit_forex.yf.download", return_value=fake_df), \
             patch("src.toolkit_forex.stockstats_wrap") as mock_wrap:
            wrapped = MagicMock()
            mock_wrap.return_value = wrapped
            wrapped.__getitem__.return_value.tail.return_value.to_csv.return_value = "macd,rsi_14\n0.01,55\n"
            result = forex_get_technical_indicators.invoke(
                {"pair": "EUR/USD", "start_date": "2023-10-01", "end_date": "2023-12-01"}
            )
        assert "Error" not in result

    def test_returns_no_data_for_empty_download(self):
        with patch("src.toolkit_forex.yf.download", return_value=pd.DataFrame()):
            result = forex_get_technical_indicators.invoke(
                {"pair": "EUR/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result == "No data to calculate indicators."

    def test_returns_error_on_exception(self):
        with patch("src.toolkit_forex.yf.download", side_effect=ValueError("bad")):
            result = forex_get_technical_indicators.invoke(
                {"pair": "EUR/USD", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result.startswith("Error calculating forex technical indicators:")


# ---------------------------------------------------------------------------
# Tavily-backed forex tools
# ---------------------------------------------------------------------------

class TestForexTavilyTools:
    def _mock_tavily(self, return_value):
        mock = MagicMock()
        mock.invoke.return_value = return_value
        return mock

    def test_central_bank_news_calls_tavily(self):
        with patch("src.toolkit_forex._tavily") as mock_fn:
            mock_fn.return_value = self._mock_tavily("ECB holds rates")
            result = forex_get_central_bank_news.invoke(
                {"pair": "EUR/USD", "trade_date": "2024-01-15"}
            )
        assert result == "ECB holds rates"

    def test_central_bank_news_query_contains_currencies(self):
        captured = {}
        def fake_tavily():
            t = MagicMock()
            def invoke(args):
                captured["query"] = args["query"]
                return "result"
            t.invoke = invoke
            return t

        with patch("src.toolkit_forex._tavily", fake_tavily):
            forex_get_central_bank_news.invoke({"pair": "EUR/USD", "trade_date": "2024-01-15"})
        assert "EUR" in captured["query"]
        assert "USD" in captured["query"]

    def test_economic_calendar_calls_tavily(self):
        with patch("src.toolkit_forex._tavily") as mock_fn:
            mock_fn.return_value = self._mock_tavily("NFP beats expectations")
            result = forex_get_economic_calendar.invoke({"trade_date": "2024-01-05"})
        assert result == "NFP beats expectations"

    def test_sentiment_calls_tavily(self):
        with patch("src.toolkit_forex._tavily") as mock_fn:
            mock_fn.return_value = self._mock_tavily("Retail long EUR/USD")
            result = forex_get_sentiment.invoke({"pair": "EUR/USD", "trade_date": "2024-01-15"})
        assert result == "Retail long EUR/USD"

    def test_macro_analysis_calls_tavily(self):
        with patch("src.toolkit_forex._tavily") as mock_fn:
            mock_fn.return_value = self._mock_tavily("Rate differential favors USD")
            result = forex_get_macro_analysis.invoke(
                {"pair": "EUR/USD", "trade_date": "2024-01-15"}
            )
        assert result == "Rate differential favors USD"

    def test_macro_context_calls_tavily(self):
        with patch("src.toolkit_forex._tavily") as mock_fn:
            mock_fn.return_value = self._mock_tavily("Risk-off mode prevails")
            result = forex_get_macro_context.invoke({"trade_date": "2024-01-15"})
        assert result == "Risk-off mode prevails"


# ---------------------------------------------------------------------------
# ForexToolkit class
# ---------------------------------------------------------------------------

class TestForexToolkit:
    def test_toolkit_exposes_correct_number_of_tools(self, config):
        tk = ForexToolkit(config)
        assert len(tk.tools) == 7

    def test_all_tools_have_invoke_method(self, config):
        tk = ForexToolkit(config)
        for t in tk.tools:
            assert hasattr(t, "invoke"), f"Tool '{t}' missing .invoke()"

    def test_analyst_descriptions_cover_all_four_analysts(self, config):
        tk = ForexToolkit(config)
        expected = {"Market Analyst", "Social Analyst", "News Analyst", "Fundamentals Analyst"}
        assert expected == set(tk.ANALYST_DESCRIPTIONS.keys())

    def test_analyst_tool_mapping_covers_all_four_analysts(self, config):
        tk = ForexToolkit(config)
        expected = {"Market Analyst", "Social Analyst", "News Analyst", "Fundamentals Analyst"}
        assert expected == set(tk.ANALYST_TOOL_MAPPING.keys())

    def test_forex_prompts_differ_from_stocks_prompts(self, config):
        from src.toolkit_stocks import StocksToolkit
        forex_tk = ForexToolkit(config)
        stocks_tk = StocksToolkit(config)
        for analyst in ("Market Analyst", "Fundamentals Analyst"):
            assert forex_tk.ANALYST_DESCRIPTIONS[analyst] != stocks_tk.ANALYST_DESCRIPTIONS[analyst]
