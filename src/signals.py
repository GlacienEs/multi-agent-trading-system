class SignalProcessor:
    """Parses the final LLM output into a clean, machine-readable trading signal."""

    VALID_SIGNALS = {"BUY", "SELL", "HOLD"}

    def __init__(self, llm):
        self.llm = llm

    def process_signal(self, full_signal: str) -> str:
        messages = [
            (
                "system",
                "You are an assistant designed to extract the final investment decision: SELL, BUY, or HOLD"
                " from a financial report. Respond with only the single-word decision.",
            ),
            ("human", full_signal),
        ]
        result = self.llm.invoke(messages).content.strip().upper()
        if result in self.VALID_SIGNALS:
            return result
        return "ERROR_UNPARSABLE_SIGNAL"


class Reflector:
    """Orchestrates the learning process: generates a lesson from an outcome and stores it in memory."""

    def __init__(self, llm):
        self.llm = llm
        self.reflection_prompt = (
            "You are an expert financial analyst. Review the trading decision/analysis, the market context,"
            " and the financial outcome.\n"
            "- First, determine if the decision was correct or incorrect based on the outcome.\n"
            "- Analyze the most critical factors that led to the success or failure.\n"
            "- Finally, formulate a concise, one-sentence lesson or heuristic that can be used to improve"
            " future decisions in similar situations.\n\n"
            "Market Context & Analysis: {situation}\n"
            "Outcome (Profit/Loss): {returns_losses}"
        )

    def reflect(self, current_state, returns_losses, memory, component_key_func):
        situation = (
            f"Reports: {current_state['market_report']} {current_state['sentiment_report']}"
            f" {current_state['news_report']} {current_state['fundamentals_report']}\n"
            f"Decision/Analysis Text: {component_key_func(current_state)}"
        )
        prompt = self.reflection_prompt.format(situation=situation, returns_losses=returns_losses)
        result = self.llm.invoke(prompt).content
        memory.add_situations([(situation, result)])
