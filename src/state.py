from typing import Annotated, Literal, Sequence, List
from typing_extensions import TypedDict
from langgraph.graph import MessagesState


class InvestDebateState(TypedDict):
    bull_history: str
    bear_history: str
    history: str
    current_response: str
    judge_decision: str
    count: int


class RiskDebateState(TypedDict):
    risky_history: str
    safe_history: str
    neutral_history: str
    history: str
    latest_speaker: str
    current_risky_response: str
    current_safe_response: str
    current_neutral_response: str
    judge_decision: str
    count: int


class AgentState(MessagesState):
    # --- Market mode ---
    # "stocks" : long-term equity investment pipeline
    # "forex"  : active currency trading pipeline
    mode: Literal["stocks", "forex"]

    # Generic asset identifier:
    #   stocks mode → ticker symbol, e.g. "AAPL"
    #   forex mode  → currency pair,  e.g. "EUR/USD"
    asset: str

    # Investment horizon:
    #   "long"     → stocks (days / weeks)
    #   "intraday" → forex  (minutes / hours)
    #   "swing"    → forex  (1–5 days)
    timeframe: Literal["long", "intraday", "swing"]

    # Legacy field kept for backward compatibility with notebook code
    company_of_interest: str

    trade_date: str
    sender: str
    market_report: str
    sentiment_report: str
    news_report: str
    fundamentals_report: str
    investment_debate_state: InvestDebateState
    investment_plan: str
    trader_investment_plan: str
    risk_debate_state: RiskDebateState
    final_trade_decision: str
