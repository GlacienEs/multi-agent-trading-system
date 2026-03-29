import yfinance as yf
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate


class Evaluation(BaseModel):
    reasoning_quality: int = Field(description="Score 1-10 on the coherence and logic.")
    evidence_based_score: int = Field(description="Score 1-10 on citation of evidence from reports.")
    actionability_score: int = Field(description="Score 1-10 on how clear and actionable the decision is.")
    justification: str = Field(description="A brief justification for the scores.")


class Audit(BaseModel):
    is_consistent: bool = Field(description="Whether the report is factually consistent with the data.")
    discrepancies: list[str] = Field(description="List of identified discrepancies.")
    justification: str = Field(description="Brief justification for the audit result.")


def evaluate_with_llm_judge(final_state: dict, deep_thinking_llm) -> Evaluation:
    evaluator_prompt = ChatPromptTemplate.from_template(
        """You are an expert financial auditor. Evaluate the 'Final Trading Decision' based on the provided 'Analyst Reports'.
        Analyst Reports:
        {reports}
        Final Trading Decision to Evaluate:
        {final_decision}
        """
    )
    evaluator_chain = evaluator_prompt | deep_thinking_llm.with_structured_output(Evaluation)
    reports_summary = (
        f"Market: {final_state['market_report']}\n"
        f"Sentiment: {final_state['sentiment_report']}\n"
        f"News: {final_state['news_report']}\n"
        f"Fundamentals: {final_state['fundamentals_report']}"
    )
    return evaluator_chain.invoke({
        "reports": reports_summary,
        "final_decision": final_state['final_trade_decision']
    })


def evaluate_ground_truth(ticker: str, trade_date: str, signal: str) -> str:
    try:
        start_date = datetime.strptime(trade_date, "%Y-%m-%d").date()
        end_date = start_date + timedelta(days=8)
        data = yf.download(ticker, start=start_date.isoformat(), end=end_date.isoformat(), progress=False)
        if len(data) < 5:
            return f"Insufficient data for ground truth evaluation. Found only {len(data)} days."

        first_trading_day_index = 0
        while data.index[first_trading_day_index].date() < start_date:
            first_trading_day_index += 1
            if first_trading_day_index >= len(data) - 5:
                return "Could not align trade date."

        open_price = data['Open'].iloc[first_trading_day_index]
        close_price_5_days_later = data['Close'].iloc[first_trading_day_index + 4]
        performance = ((close_price_5_days_later - open_price) / open_price) * 100

        result = "INCORRECT DECISION"
        if (signal == "BUY" and performance > 1) or \
           (signal == "SELL" and performance < -1) or \
           (signal == "HOLD" and -1 <= performance <= 1):
            result = "CORRECT DECISION"

        return (
            f"Agent Signal: {signal} on {trade_date}\n"
            f"Opening Price on {data.index[first_trading_day_index].strftime('%Y-%m-%d')}: ${float(open_price):.2f}\n"
            f"Closing Price 5 days later ({data.index[first_trading_day_index+4].strftime('%Y-%m-%d')}): ${float(close_price_5_days_later):.2f}\n"
            f"5-Day Performance: {float(performance):.2f}%\n"
            f"Verdict: {result}"
        )
    except Exception as e:
        return f"Error during ground truth evaluation: {e}"
