from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import ToolNode, tools_condition
from src.models import quick_thinking_llm
from src.tools import toolkit


def create_analyst_node(llm, toolkit, system_message: str, tools: list, output_field: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI assistant, collaborating with other assistants."
         " Use the provided tools to progress towards answering the question."
         " If you are unable to fully answer, that's OK; another assistant with different tools"
         " will help where you left off. Execute what you can to make progress."
         " You have access to the following tools: {tool_names}.\n{system_message}"
         " For your reference, the current date is {current_date}. The company we want to look at is {ticker}"),
        MessagesPlaceholder(variable_name="messages"),
    ])
    prompt = prompt.partial(system_message=system_message)
    prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
    chain = prompt | llm.bind_tools(tools)

    def analyst_node(state):
        prompt_with_data = prompt.partial(
            current_date=state["trade_date"],
            ticker=state["company_of_interest"]
        )
        result = prompt_with_data.invoke(state["messages"])
        report = ""
        if not result.tool_calls:
            report = result.content
        return {"messages": [result], output_field: report}

    return analyst_node


market_analyst_node = create_analyst_node(
    quick_thinking_llm, toolkit,
    "You are a trading assistant specialized in analyzing financial markets. Your role is to select the most relevant technical indicators to analyze a stock's price action, momentum, and volatility. You must use your tools to get historical data and then generate a report with your findings, including a summary table.",
    [toolkit.get_yfinance_data, toolkit.get_technical_indicators],
    "market_report"
)

social_analyst_node = create_analyst_node(
    quick_thinking_llm, toolkit,
    "You are a social media analyst. Your job is to analyze social media posts and public sentiment for a specific company over the past week. Use your tools to find relevant discussions and write a comprehensive report detailing your analysis, insights, and implications for traders, including a summary table.",
    [toolkit.get_social_media_sentiment],
    "sentiment_report"
)

news_analyst_node = create_analyst_node(
    quick_thinking_llm, toolkit,
    "You are a news researcher analyzing recent news and trends over the past week. Write a comprehensive report on the current state of the world relevant for trading and macroeconomics. Use your tools to be comprehensive and provide detailed analysis, including a summary table.",
    [toolkit.get_finnhub_news, toolkit.get_macroeconomic_news],
    "news_report"
)

fundamentals_analyst_node = create_analyst_node(
    quick_thinking_llm, toolkit,
    "You are a researcher analyzing fundamental information about a company. Write a comprehensive report on the company's financials, insider sentiment, and transactions to gain a full view of its fundamental health, including a summary table.",
    [toolkit.get_fundamental_analysis],
    "fundamentals_report"
)
