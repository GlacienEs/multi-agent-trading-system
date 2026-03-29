import os
from dotenv import load_dotenv

load_dotenv()

config = {
    "results_dir": "./results",
    "llm_provider": "openai",
    "deep_think_llm": "gpt-4o",
    "quick_think_llm": "gpt-4o-mini",
    "backend_url": "https://api.openai.com/v1",
    "max_debate_rounds": 2,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    "online_tools": True,
    "data_cache_dir": "./data_cache",
    "chroma_db_dir": "./chroma_db",
}

os.makedirs(config["data_cache_dir"], exist_ok=True)
os.makedirs(config["results_dir"], exist_ok=True)
os.makedirs(config["chroma_db_dir"], exist_ok=True)

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "MultiAgent-Trading-MVP"
