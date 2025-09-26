import pytest
from ragas import SingleTurnSample
from ragas.metrics import LLMContextRecall


@pytest.mark.asyncio
async def test_context_recall_high(langchain_llm):
    # Retrieved contexts cover most of the necessary information
    user_input = "What is the largest planet in the Solar System?"
    retrieved_contexts = [
        "Jupiter is the largest planet in our Solar System by mass and volume.",
        "Gas giants like Jupiter and Saturn are much larger than terrestrial planets.",
        "Jupiter has a strong magnetic field and dozens of moons, including Ganymede.",
        "The largest planet in the Solar System is Jupiter.",
        "Jupiter's mass exceeds the total mass of all other planets combined.",
    ]
    llm_response = "The largest planet in the Solar System is Jupiter."

    sample = SingleTurnSample(
        user_input=user_input,
        response=llm_response,
        reference=(
            "Jupiter is the largest planet in the Solar System. "
            "Jupiter is a gas giant, larger than all other planets combined by mass."
        ),
        retrieved_contexts=retrieved_contexts,
    )

    metric = LLMContextRecall(llm=langchain_llm)

    # Compute single-turn Context Recall
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Context Recall score:", score)

    # Expect high recall
    assert score > 0.7

@pytest.mark.asyncio
async def test_context_recall_low(langchain_llm):
    # Retrieved contexts miss necessary information to answer the question
    user_input = "What is the largest planet in the Solar System?"
    retrieved_contexts = [
        "Mount Everest is the Earth’s highest mountain.",
        "Bananas are rich in potassium.",
        "Photosynthesis converts light energy into chemical energy in plants.",
    ]
    llm_response = "The largest planet is known for its rings and icy surface."

    sample = SingleTurnSample(
        user_input=user_input,
        response=llm_response,
        reference=(
            "Jupiter is the largest planet in the Solar System. "
            "Jupiter is a gas giant with a much greater mass than Earth."
        ),
        retrieved_contexts=retrieved_contexts,
    )

    metric = LLMContextRecall(llm=langchain_llm)

    # Compute single-turn Context Recall
    score = await metric.single_turn_ascore(sample)

    # Print the score
    print("Context Recall score:", score)

    # Expect low recall
    assert score < 0.4
