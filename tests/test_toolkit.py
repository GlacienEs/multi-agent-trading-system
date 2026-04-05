"""
Tests for src/toolkit.py

Strategy: patch every external library (yfinance, finnhub, stockstats, tavily)
so tests run offline and without API keys.
"""
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.toolkit import (
    get_yfinance_data,
    get_technical_indicators,
    get_finnhub_news,
    get_social_media_sentiment,
    get_fundamental_analysis,
    get_macroeconomic_news,
    Toolkit,
)


# ---------------------------------------------------------------------------
# get_yfinance_data
# ---------------------------------------------------------------------------

class TestGetYfinanceData:
    def test_returns_csv_on_valid_ticker(self):
        fake_df = pd.DataFrame(
            {"Open": [150.0], "Close": [155.0], "Volume": [1000000]},
            index=pd.to_datetime(["2024-01-02"]),
        )
        with patch("src.toolkit.yf.Ticker") as mock_ticker_cls:
            mock_ticker_cls.return_value.history.return_value = fake_df
            result = get_yfinance_data.invoke(
                {"symbol": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert "Open" in result
        assert "150.0" in result

    def test_returns_no_data_message_for_empty_dataframe(self):
        with patch("src.toolkit.yf.Ticker") as mock_ticker_cls:
            mock_ticker_cls.return_value.history.return_value = pd.DataFrame()
            result = get_yfinance_data.invoke(
                {"symbol": "FAKE", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert "No data found" in result
        assert "FAKE" in result

    def test_returns_error_string_on_api_exception(self):
        with patch("src.toolkit.yf.Ticker") as mock_ticker_cls:
            mock_ticker_cls.return_value.history.side_effect = RuntimeError("network error")
            result = get_yfinance_data.invoke(
                {"symbol": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result.startswith("Error fetching Yahoo Finance data:")
        assert "network error" in result

    def test_ticker_symbol_is_uppercased(self):
        fake_df = pd.DataFrame(
            {"Close": [100.0]}, index=pd.to_datetime(["2024-01-02"])
        )
        with patch("src.toolkit.yf.Ticker") as mock_ticker_cls:
            mock_ticker_cls.return_value.history.return_value = fake_df
            get_yfinance_data.invoke(
                {"symbol": "aapl", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
            mock_ticker_cls.assert_called_once_with("AAPL")


# ---------------------------------------------------------------------------
# get_technical_indicators
# ---------------------------------------------------------------------------

class TestGetTechnicalIndicators:
    def _make_ohlcv(self):
        return pd.DataFrame(
            {
                "Open": [100.0] * 60,
                "High": [105.0] * 60,
                "Low": [95.0] * 60,
                "Close": [102.0] * 60,
                "Volume": [1_000_000] * 60,
            },
            index=pd.date_range("2023-10-01", periods=60),
        )

    def test_returns_csv_with_indicators(self):
        fake_df = self._make_ohlcv()

        with patch("src.toolkit.yf.download", return_value=fake_df), \
             patch("src.toolkit.stockstats_wrap") as mock_wrap:
            # stockstats_wrap(df) returns a wrapped object.
            # wrapped[column_list] → .tail() → .to_csv() must return a string.
            wrapped = MagicMock()
            mock_wrap.return_value = wrapped
            wrapped.__getitem__.return_value.tail.return_value.to_csv.return_value = "macd,rsi_14\n1,2\n"
            result = get_technical_indicators.invoke(
                {"symbol": "AAPL", "start_date": "2023-10-01", "end_date": "2023-12-01"}
            )
        assert "Error" not in result
        assert "macd" in result

    def test_returns_no_data_message_for_empty_download(self):
        with patch("src.toolkit.yf.download", return_value=pd.DataFrame()):
            result = get_technical_indicators.invoke(
                {"symbol": "FAKE", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result == "No data to calculate indicators."

    def test_returns_error_string_on_exception(self):
        with patch("src.toolkit.yf.download", side_effect=ValueError("bad input")):
            result = get_technical_indicators.invoke(
                {"symbol": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-05"}
            )
        assert result.startswith("Error calculating stockstats indicators:")


# ---------------------------------------------------------------------------
# get_finnhub_news
# ---------------------------------------------------------------------------

class TestGetFinnhubNews:
    def test_returns_formatted_news_on_success(self):
        fake_news = [
            {"headline": "Apple beats earnings", "summary": "Strong Q4 results."},
            {"headline": "Apple new product launch", "summary": "iPhone 16 announced."},
        ]
        with patch("src.toolkit.finnhub.Client") as mock_client_cls, \
             patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"}):
            mock_client_cls.return_value.company_news.return_value = fake_news
            result = get_finnhub_news.invoke(
                {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-10"}
            )
        assert "Apple beats earnings" in result
        assert "Strong Q4 results." in result

    def test_returns_no_news_found_for_empty_list(self):
        with patch("src.toolkit.finnhub.Client") as mock_client_cls, \
             patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"}):
            mock_client_cls.return_value.company_news.return_value = []
            result = get_finnhub_news.invoke(
                {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-10"}
            )
        assert result == "No Finnhub news found."

    def test_limits_to_5_news_items(self):
        fake_news = [{"headline": f"Headline {i}", "summary": "."} for i in range(10)]
        with patch("src.toolkit.finnhub.Client") as mock_client_cls, \
             patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"}):
            mock_client_cls.return_value.company_news.return_value = fake_news
            result = get_finnhub_news.invoke(
                {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-10"}
            )
        # Only first 5 headlines should appear
        assert "Headline 4" in result
        assert "Headline 5" not in result

    def test_returns_error_string_on_api_exception(self):
        with patch("src.toolkit.finnhub.Client") as mock_client_cls, \
             patch.dict("os.environ", {"FINNHUB_API_KEY": "test_key"}):
            mock_client_cls.return_value.company_news.side_effect = Exception("API error")
            result = get_finnhub_news.invoke(
                {"ticker": "AAPL", "start_date": "2024-01-01", "end_date": "2024-01-10"}
            )
        assert result.startswith("Error fetching Finnhub news:")


# ---------------------------------------------------------------------------
# Tavily-backed tools (share the same mock pattern)
# ---------------------------------------------------------------------------

class TestTavilyTools:
    def _mock_tavily_tool(self, return_value="mock search result"):
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = return_value
        return mock_tool

    def test_get_social_media_sentiment_calls_tavily(self):
        mock_tool = self._mock_tavily_tool("bullish sentiment")
        with patch("src.toolkit._get_tavily_tool", return_value=mock_tool):
            result = get_social_media_sentiment.invoke({"ticker": "AAPL", "trade_date": "2024-01-15"})
        assert result == "bullish sentiment"
        mock_tool.invoke.assert_called_once()

    def test_get_fundamental_analysis_calls_tavily(self):
        mock_tool = self._mock_tavily_tool("PE ratio is 28")
        with patch("src.toolkit._get_tavily_tool", return_value=mock_tool):
            result = get_fundamental_analysis.invoke({"ticker": "AAPL", "trade_date": "2024-01-15"})
        assert result == "PE ratio is 28"

    def test_get_macroeconomic_news_calls_tavily(self):
        mock_tool = self._mock_tavily_tool("Fed holds rates")
        with patch("src.toolkit._get_tavily_tool", return_value=mock_tool):
            result = get_macroeconomic_news.invoke({"trade_date": "2024-01-15"})
        assert result == "Fed holds rates"


# ---------------------------------------------------------------------------
# Toolkit class
# ---------------------------------------------------------------------------

class TestToolkit:
    def test_toolkit_exposes_all_tool_functions(self, config):
        # LangChain @tool returns a StructuredTool (not a plain callable), but it
        # must have an .invoke() method to be usable as an agent tool.
        tk = Toolkit(config)
        for attr in (
            "get_yfinance_data",
            "get_technical_indicators",
            "get_finnhub_news",
            "get_social_media_sentiment",
            "get_fundamental_analysis",
            "get_macroeconomic_news",
        ):
            tool_obj = getattr(tk, attr)
            assert hasattr(tool_obj, "invoke"), f"{attr} must have an .invoke() method"
            assert hasattr(tool_obj, "name"), f"{attr} must have a .name attribute"

    def test_toolkit_stores_config(self, config):
        tk = Toolkit(config)
        assert tk.config is config
