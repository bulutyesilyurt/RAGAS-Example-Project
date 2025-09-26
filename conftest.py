import os
import pytest
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper


@pytest.fixture(scope="session")
def langchain_llm() -> LangchainLLMWrapper:
    """Provides a LangChain LLM wrapped for Ragas tests.

    - Loads OPENAI_API_KEY from environment/.env
    - Creates ChatOpenAI(model="gpt-4", temperature=0)
    - Wraps it with LangchainLLMWrapper for use in Ragas metrics
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Please set it in your environment or .env file."
        )

    chat = ChatOpenAI(model="gpt-4", temperature=0, api_key=api_key)
    langchain_llm = LangchainLLMWrapper(chat)
    return langchain_llm

