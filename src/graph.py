from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, END

from src.config import config
from src.state import AgentState
from src.tools import toolkit
from src.agents.analysts import (
    market_analyst_node, social_analyst_node,
    news_analyst_node, fundamentals_analyst_node
)
from src.agents.researchers import (
    bull_researcher_node, bear_researcher_node, research_manager_node
)
from src.agents.traders import (
    trader_node, risky_node, safe_node, neutral_node, risk_manager_node
)


class ConditionalLogic:
    def __init__(self, max_debate_rounds: int = 1, max_risk_discuss_rounds: int = 1):
        self.max_debate_rounds = max_debate_rounds
        self.max_risk_discuss_rounds = max_risk_discuss_rounds

    def should_continue_analyst(self, state: AgentState) -> str:
        return "tools" if tools_condition(state) == "tools" else "continue"

    def should_continue_debate(self, state: AgentState) -> str:
        if state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds:
            return "Research Manager"
        return "Bear Researcher" if state["investment_debate_state"]["current_response"].startswith("Bull") else "Bull Researcher"

    def should_continue_risk_analysis(self, state: AgentState) -> str:
        if state["risk_debate_state"]["count"] >= 3 * self.max_risk_discuss_rounds:
            return "Risk Judge"
        speaker = state["risk_debate_state"]["latest_speaker"]
        if speaker == "Risky Analyst":
            return "Safe Analyst"
        if speaker == "Safe Analyst":
            return "Neutral Analyst"
        return "Risky Analyst"


def create_msg_delete():
    def delete_messages(state):
        return {
            "messages": [RemoveMessage(id=m.id) for m in state["messages"]]
            + [HumanMessage(content="Continue")]
        }
    return delete_messages


conditional_logic = ConditionalLogic(
    max_debate_rounds=config['max_debate_rounds'],
    max_risk_discuss_rounds=config['max_risk_discuss_rounds']
)
msg_clear_node = create_msg_delete()

all_tools = [
    toolkit.get_yfinance_data,
    toolkit.get_technical_indicators,
    toolkit.get_finnhub_news,
    toolkit.get_social_media_sentiment,
    toolkit.get_fundamental_analysis,
    toolkit.get_macroeconomic_news,
]
tool_node = ToolNode(all_tools)

workflow = StateGraph(AgentState)

# Analyst nodes
workflow.add_node("Market Analyst", market_analyst_node)
workflow.add_node("Social Analyst", social_analyst_node)
workflow.add_node("News Analyst", news_analyst_node)
workflow.add_node("Fundamentals Analyst", fundamentals_analyst_node)
workflow.add_node("tools", tool_node)
workflow.add_node("Msg Clear", msg_clear_node)

# Researcher nodes
workflow.add_node("Bull Researcher", bull_researcher_node)
workflow.add_node("Bear Researcher", bear_researcher_node)
workflow.add_node("Research Manager", research_manager_node)

# Trader and risk nodes
workflow.add_node("Trader", trader_node)
workflow.add_node("Risky Analyst", risky_node)
workflow.add_node("Safe Analyst", safe_node)
workflow.add_node("Neutral Analyst", neutral_node)
workflow.add_node("Risk Judge", risk_manager_node)

# Entry point
workflow.set_entry_point("Market Analyst")

# Analyst ReAct loops
workflow.add_conditional_edges("Market Analyst", conditional_logic.should_continue_analyst, {"tools": "tools", "continue": "Msg Clear"})
workflow.add_edge("tools", "Market Analyst")
workflow.add_edge("Msg Clear", "Social Analyst")

workflow.add_conditional_edges("Social Analyst", conditional_logic.should_continue_analyst, {"tools": "tools", "continue": "News Analyst"})
workflow.add_edge("tools", "Social Analyst")

workflow.add_conditional_edges("News Analyst", conditional_logic.should_continue_analyst, {"tools": "tools", "continue": "Fundamentals Analyst"})
workflow.add_edge("tools", "News Analyst")

workflow.add_conditional_edges("Fundamentals Analyst", conditional_logic.should_continue_analyst, {"tools": "tools", "continue": "Bull Researcher"})
workflow.add_edge("tools", "Fundamentals Analyst")

# Research debate loop
workflow.add_conditional_edges("Bull Researcher", conditional_logic.should_continue_debate)
workflow.add_conditional_edges("Bear Researcher", conditional_logic.should_continue_debate)
workflow.add_edge("Research Manager", "Trader")

# Risk debate loop
workflow.add_edge("Trader", "Risky Analyst")
workflow.add_conditional_edges("Risky Analyst", conditional_logic.should_continue_risk_analysis)
workflow.add_conditional_edges("Safe Analyst", conditional_logic.should_continue_risk_analysis)
workflow.add_conditional_edges("Neutral Analyst", conditional_logic.should_continue_risk_analysis)

workflow.add_edge("Risk Judge", END)

trading_graph = workflow.compile()
