import pytest
from ragas import SingleTurnSample
from ragas.metrics import Faithfulness


@pytest.mark.asyncio
async def test_faithfulness_high(langchain_llm):
    # Response is well-supported by the provided contexts → high faithfulness expected
    user_input = "Summarize two key facts about the Eiffel Tower."
    retrieved_contexts = [
        "The Eiffel Tower is located in Paris, France.",
        "It was completed in 1889 for the Exposition Universelle (World's Fair).",
        "The structure was designed by the engineer Gustave Eiffel and stands roughly 300 meters tall.",
    ]
    llm_response = "The Eiffel Tower in Paris was completed in 1889 for the World's Fair, and it was designed by Gustave Eiffel."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    metric = Faithfulness(llm=langchain_llm)
    score = await metric.single_turn_ascore(sample)

    print("Faithfulness score (high):", score)
    assert score > 0.7

@pytest.mark.asyncio
async def test_faithfulness_low(langchain_llm):
    # Response contains hallucinations not supported by the contexts → low faithfulness expected
    user_input = "Summarize two key facts about the Eiffel Tower."
    retrieved_contexts = [
        "The Eiffel Tower is located in Paris, France.",
        "It was completed in 1889 for the Exposition Universelle (World's Fair).",
        "The structure was designed by the engineer Gustave Eiffel and stands roughly 300 meters tall.",
    ]
    llm_response = "The Eiffel Tower was completed in 1920 and is located in Berlin, designed by Albert Einstein."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    metric = Faithfulness(llm=langchain_llm)
    score = await metric.single_turn_ascore(sample)

    print("Faithfulness score (low):", score)
    assert score < 0.4
