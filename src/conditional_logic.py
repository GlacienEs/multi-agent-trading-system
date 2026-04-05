from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.graph import END
from langgraph.prebuilt import tools_condition

from src.state import AgentState


class ConditionalLogic:
    def __init__(self, max_debate_rounds=1, max_risk_discuss_rounds=1):
        self.max_debate_rounds = max_debate_rounds
        self.max_risk_discuss_rounds = max_risk_discuss_rounds

    def should_continue_analyst(self, state: AgentState):
        return "tools" if tools_condition(state) == "tools" else "continue"

    def should_continue_debate(self, state: AgentState) -> str:
        if state["investment_debate_state"]["count"] >= 2 * self.max_debate_rounds:
            return "Research Manager"
        return (
            "Bear Researcher"
            if state["investment_debate_state"]["current_response"].startswith("Bull")
            else "Bull Researcher"
        )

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
