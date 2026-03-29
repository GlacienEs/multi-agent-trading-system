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


def empty_invest_debate() -> InvestDebateState:
    return InvestDebateState({
        'history': '', 'current_response': '', 'count': 0,
        'bull_history': '', 'bear_history': '', 'judge_decision': ''
    })


def empty_risk_debate() -> RiskDebateState:
    return RiskDebateState({
        'history': '', 'latest_speaker': '',
        'current_risky_response': '', 'current_safe_response': '',
        'current_neutral_response': '', 'count': 0,
        'risky_history': '', 'safe_history': '',
        'neutral_history': '', 'judge_decision': ''
    })
