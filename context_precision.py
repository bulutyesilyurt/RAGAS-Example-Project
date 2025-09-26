import pytest
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithoutReference


@pytest.mark.asyncio
async def test_context_precision_high(langchain_llm):
    # Hardcoded single-turn example with highly relevant context and answer
    user_input = "What is the capital of France?"
    retrieved_contexts = [
        "Paris is the capital and most populous city of France.",
        "France is a country in Western Europe.",
        "Paris lies on the river Seine and serves as the nation's political center.",
        "The capital city of France is Paris, renowned for landmarks like the Eiffel Tower.",
        "France's administrative capital has been Paris since the late 10th century.",
    ]
    llm_response = "The capital of France is Paris, located on the Seine and serving as the political center."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    metric = LLMContextPrecisionWithoutReference(llm=langchain_llm)

    # Compute single-turn Context Precision
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Context Precision score:", score)

    # Assert high-enough score
    assert score > 0.7

@pytest.mark.asyncio
async def test_context_precision_low(langchain_llm):
    # Hardcoded single-turn example with mostly irrelevant context
    user_input = "What is the capital of France?"
    retrieved_contexts = [
        "Mount Everest is the Earth’s highest mountain above sea level.",
        "Bananas are rich in potassium and are widely cultivated in tropical regions.",
        "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
        "Basketball is played by two teams of five players on a rectangular court.",
        "France's administrative capital has been Paris since the late 10th century.",
    ]
    llm_response = "Paris is often associated with fashion and cuisine; meanwhile, Mount Everest is in Nepal."

    sample = SingleTurnSample(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        response=llm_response,
    )

    metric = LLMContextPrecisionWithoutReference(llm=langchain_llm)

    # Compute single-turn Context Precision
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Context Precision score:", score)

    # Assert low score
    assert score < 0.4

