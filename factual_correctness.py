import pytest
from ragas import SingleTurnSample
from ragas.metrics import Faithfulness


@pytest.mark.asyncio
async def test_factual_correctness_high(langchain_llm):
    # Model response states facts that are correct per the provided contexts
    user_input = "State two facts about the Great Wall of China."
    retrieved_contexts = [
        "The Great Wall of China is a series of fortifications built across the historical northern borders of China.",
        "Much of the existing wall was built during the Ming dynasty (1368–1644).",
        "The wall stretches across thousands of kilometers and includes walls, trenches, and natural barriers.",
    ]
    llm_response = "The Great Wall is a vast series of fortifications across northern China, and much of what remains today dates to the Ming dynasty."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
        reference=(
            "The Great Wall is a series of fortifications across northern China, and much of the extant sections"
            " were built during the Ming dynasty (1368–1644)."
        ),
    )

    metric = Faithfulness(llm=langchain_llm)
    score = await metric.single_turn_ascore(sample)

    print("Factual Correctness (high) score:", score)
    assert score > 0.7

@pytest.mark.asyncio
async def test_factual_correctness_low(langchain_llm):
    # Model response contains factual errors relative to the provided contexts
    user_input = "State two facts about the Great Wall of China."
    retrieved_contexts = [
        "The Great Wall of China is a series of fortifications built across the historical northern borders of China.",
        "Much of the existing wall was built during the Ming dynasty (1368–1644).",
        "The wall stretches across thousands of kilometers and includes walls, trenches, and natural barriers.",
    ]
    llm_response = "The Great Wall is primarily located in northern China and was constructed entirely during the Han dynasty between 1368–1644."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
        reference=(
            "The Great Wall is a series of fortifications across northern China, and much of the extant sections"
            " were built during the Ming dynasty (1368–1644)."
        ),
    )

    metric = Faithfulness(llm=langchain_llm)
    score = await metric.single_turn_ascore(sample)

    print("Factual Correctness (low) score:", score)
    assert score < 0.7
