"""
Stocks toolkit — tools for equity analysis (long-term investment mode).

Wraps Yahoo Finance, Finnhub, and Tavily to provide the data that stock
analyst agents need.
"""
import os
from typing import Annotated, List

import finnhub
import pandas as pd
import yfinance as yf
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import BaseTool, tool
from stockstats import wrap as stockstats_wrap

from src.toolkit_base import BaseToolkit


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

@tool
def stocks_get_price_data(
    symbol: Annotated[str, "Ticker symbol of the company (e.g. AAPL)"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve daily OHLCV stock price data from Yahoo Finance."""
    try:
        ticker = yf.Ticker(symbol.upper())
        data = ticker.history(start=start_date, end=end_date)
        if data.empty:
            return f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        return data.to_csv()
    except Exception as e:
        return f"Error fetching Yahoo Finance data: {e}"


@tool
def stocks_get_technical_indicators(
    symbol: Annotated[str, "Ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """Retrieve key technical indicators for a stock (MACD, RSI, Bollinger Bands, SMAs)."""
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if df.empty:
            return "No data to calculate indicators."
        stock_df = stockstats_wrap(df)
        indicators = stock_df[
            ["macd", "rsi_14", "boll", "boll_ub", "boll_lb", "close_50_sma", "close_200_sma"]
        ]
        return indicators.tail().to_csv()
    except Exception as e:
        return f"Error calculating technical indicators: {e}"


@tool
def stocks_get_news(ticker: str, start_date: str, end_date: str) -> str:
    """Get company-specific news headlines from Finnhub."""
    try:
        finnhub_client = finnhub.Client(api_key=os.environ["FINNHUB_API_KEY"])
        news_list = finnhub_client.company_news(ticker, _from=start_date, to=end_date)
        items = []
        for news in news_list[:5]:
            items.append(f"Headline: {news['headline']}\nSummary: {news['summary']}")
        return "\n\n".join(items) if items else "No news found."
    except Exception as e:
        return f"Error fetching Finnhub news: {e}"


def _tavily():
    return TavilySearchResults(max_results=3)


@tool
def stocks_get_sentiment(ticker: str, trade_date: str) -> str:
    """Search for social media and analyst sentiment about a stock."""
    query = f"social media sentiment and analyst opinions for {ticker} stock around {trade_date}"
    return _tavily().invoke({"query": query})


@tool
def stocks_get_fundamental_analysis(ticker: str, trade_date: str) -> str:
    """Search for fundamental analysis: P/E ratio, revenue, earnings, guidance."""
    query = f"fundamental analysis earnings revenue P/E ratio for {ticker} stock around {trade_date}"
    return _tavily().invoke({"query": query})


@tool
def stocks_get_macro_context(trade_date: str) -> str:
    """Search for macroeconomic news affecting equity markets."""
    query = f"macroeconomic news interest rates inflation affecting stock market on {trade_date}"
    return _tavily().invoke({"query": query})


# ---------------------------------------------------------------------------
# Toolkit class
# ---------------------------------------------------------------------------

class StocksToolkit(BaseToolkit):
    """Toolkit for equity (stock) analysis."""

    ANALYST_TOOLS = [
        stocks_get_price_data,
        stocks_get_technical_indicators,
        stocks_get_news,
        stocks_get_sentiment,
        stocks_get_fundamental_analysis,
        stocks_get_macro_context,
    ]

    # Human-readable descriptions used in agent system prompts
    ANALYST_DESCRIPTIONS = {
        "Market Analyst": (
            "You are a Market Analyst specializing in equities. Analyze price action, "
            "volume, and technical indicators for the given stock."
        ),
        "Social Analyst": (
            "You are a Sentiment Analyst. Assess social media and analyst sentiment "
            "for the given stock."
        ),
        "News Analyst": (
            "You are a News Analyst. Gather and interpret company-specific news, "
            "earnings releases, and corporate events."
        ),
        "Fundamentals Analyst": (
            "You are a Fundamentals Analyst. Evaluate the company's financial health: "
            "P/E, revenue growth, earnings, and forward guidance."
        ),
    }

    # Which tools each analyst gets
    ANALYST_TOOL_MAPPING = {
        "Market Analyst": [stocks_get_price_data, stocks_get_technical_indicators],
        "Social Analyst": [stocks_get_sentiment],
        "News Analyst": [stocks_get_news],
        "Fundamentals Analyst": [stocks_get_fundamental_analysis, stocks_get_macro_context],
    }

    @property
    def tools(self) -> List[BaseTool]:
        return self.ANALYST_TOOLS

    def get_price_data(self, symbol, start_date, end_date):
        return stocks_get_price_data.invoke(
            {"symbol": symbol, "start_date": start_date, "end_date": end_date}
        )

    def get_technical_indicators(self, symbol, start_date, end_date):
        return stocks_get_technical_indicators.invoke(
            {"symbol": symbol, "start_date": start_date, "end_date": end_date}
        )

    def get_news(self, symbol, start_date, end_date):
        return stocks_get_news.invoke(
            {"ticker": symbol, "start_date": start_date, "end_date": end_date}
        )

    def get_sentiment(self, symbol, trade_date):
        return stocks_get_sentiment.invoke({"ticker": symbol, "trade_date": trade_date})

    def get_fundamental_analysis(self, symbol, trade_date):
        return stocks_get_fundamental_analysis.invoke(
            {"ticker": symbol, "trade_date": trade_date}
        )

    def get_macro_context(self, trade_date):
        return stocks_get_macro_context.invoke({"trade_date": trade_date})
