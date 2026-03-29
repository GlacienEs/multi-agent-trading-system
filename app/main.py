import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage
from src.config import config
from src.state import AgentState, empty_invest_debate, empty_risk_debate
from src.graph import trading_graph
from src.processors import SignalProcessor
from src.models import quick_thinking_llm


def run_analysis(ticker: str, trade_date: str) -> dict:
    graph_input = AgentState(
        messages=[HumanMessage(content=f"Analyze {ticker} for trading on {trade_date}")],
        company_of_interest=ticker,
        trade_date=trade_date,
        investment_debate_state=empty_invest_debate(),
        risk_debate_state=empty_risk_debate(),
    )

    graph_config = {"recursion_limit": config['max_recur_limit']}
    final_state = None

    for chunk in trading_graph.stream(graph_input, config=graph_config):
        node_name = list(chunk.keys())[0]
        print(f"[{node_name}] done")
        final_state = chunk[node_name]

    if final_state is None:
        raise RuntimeError("Graph execution produced no output.")

    signal_processor = SignalProcessor(quick_thinking_llm)
    signal = signal_processor.process_signal(final_state.get('final_trade_decision', ''))

    return {
        "ticker": ticker,
        "trade_date": trade_date,
        "signal": signal,
        "final_decision": final_state.get('final_trade_decision', ''),
        "market_report": final_state.get('market_report', ''),
        "sentiment_report": final_state.get('sentiment_report', ''),
        "news_report": final_state.get('news_report', ''),
        "fundamentals_report": final_state.get('fundamentals_report', ''),
        "investment_plan": final_state.get('investment_plan', ''),
        "trader_plan": final_state.get('trader_investment_plan', ''),
        "risk_debate": final_state.get('risk_debate_state', {}).get('history', ''),
    }


if __name__ == "__main__":
    import datetime
    ticker = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    trade_date = sys.argv[2] if len(sys.argv) > 2 else (
        datetime.date.today() - datetime.timedelta(days=2)
    ).strftime('%Y-%m-%d')

    result = run_analysis(ticker, trade_date)
    print(f"\n=== SIGNAL: {result['signal']} ===")
    print(result['final_decision'])
