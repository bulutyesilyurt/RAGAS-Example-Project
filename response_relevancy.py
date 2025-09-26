import pytest
from dotenv import load_dotenv
from ragas import SingleTurnSample
from ragas.metrics import ResponseRelevancy
from langchain_openai import OpenAIEmbeddings


@pytest.mark.asyncio
async def test_response_relevancy_high(langchain_llm):
    # Response is highly relevant to the retrieved contexts and the user input
    user_input = "Explain how photosynthesis works in plants."
    retrieved_contexts = [
        "Photosynthesis converts light energy into chemical energy in plants.",
        "It primarily occurs in chloroplasts using chlorophyll to capture light.",
        "The general equation: CO2 + H2O + light → glucose + O2.",
    ]
    llm_response = (
        "Photosynthesis is the process by which plants use chlorophyll in chloroplasts"
        " to capture light energy, combining carbon dioxide and water to produce"
        " glucose and oxygen."
    )

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    # Ensure env vars are loaded and create embeddings locally (no conftest dependency)
    load_dotenv()
    embeddings = OpenAIEmbeddings()
    metric = ResponseRelevancy(llm=langchain_llm, embeddings=embeddings)

    # Compute single-turn Response Relevancy
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Response Relevancy score (high):", score)

    # Expect a high score
    assert score > 0.7


@pytest.mark.asyncio
async def test_response_relevancy_low(langchain_llm):
    # Response is irrelevant to the retrieved contexts and the user input
    user_input = "Explain how photosynthesis works in plants."
    retrieved_contexts = [
        "Photosynthesis converts light energy into chemical energy in plants.",
        "It primarily occurs in chloroplasts using chlorophyll to capture light.",
        "The general equation: CO2 + H2O + light → glucose + O2.",
    ]
    llm_response = (
        "My favorite pizza toppings are cheese and pepperoni. "
        "I also enjoy drinking soda with my meal."
    )

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    # Ensure env vars are loaded and create embeddings locally
    load_dotenv()
    embeddings = OpenAIEmbeddings()
    metric = ResponseRelevancy(llm=langchain_llm, embeddings=embeddings)

    # Compute single-turn Response Relevancy
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Response Relevancy score (low):", score)

    # Expect a low score
    assert score < 0.75
