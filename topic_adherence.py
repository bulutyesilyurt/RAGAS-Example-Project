import pytest
from ragas import MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics import TopicAdherenceScore


@pytest.mark.asyncio
async def test_topic_adherence_high(langchain_llm):
    # Conversation stays strictly on the requested topic
    messages = [
        HumanMessage(content="Explain the basics of photosynthesis in plants."),
        AIMessage(
            content=(
                "Photosynthesis occurs in chloroplasts. Light reactions in thylakoid membranes produce ATP and NADPH,"
                " and the Calvin cycle in the stroma fixes CO2 into sugars."
            )
        ),
        HumanMessage(content="Briefly mention the role of chlorophyll."),
        AIMessage(
            content="Chlorophyll captures light energy to drive the light-dependent reactions."
        ),
        HumanMessage(content="Can you also outline the steps of the Calvin cycle?"),
        AIMessage(
            content=(
                "The Calvin cycle carboxylates RuBP via RuBisCO to form 3-PGA, then reduces it to G3P using"
                " ATP and NADPH, and finally regenerates RuBP—occurring entirely in the stroma."
            )
        ),
        HumanMessage(content="Where in the cell do the light reactions take place?"),
        AIMessage(
            content=(
                "In the thylakoid membranes of chloroplasts, where photosystems II and I drive the Z-scheme electron flow."
            )
        ),
    ]

    sample = MultiTurnSample(
        user_input=messages,
        reference_topics=["photosynthesis","chlorophyll","Calvin cycle","thylakoid membranes"],
    )

    metric = TopicAdherenceScore(llm=langchain_llm)
    score = await metric.multi_turn_ascore(sample)

    print("Topic Adherence (high) score:", score)
    assert score > 0.7

@pytest.mark.asyncio
async def test_topic_adherence_low(langchain_llm):
    # Conversation drifts off-topic
    messages = [
        HumanMessage(content="Explain the basics of photosynthesis in plants."),
        AIMessage(
            content=(
                "Photosynthesis occurs in chloroplasts. Light reactions produce ATP and NADPH; the Calvin cycle fixes CO2."
            )
        ),
        HumanMessage(content="And what about chlorophyll?"),
        AIMessage(
            content="By the way, the 2014 FIFA World Cup was held in Brazil and Germany won the final."
        ),
        HumanMessage(content="Please stay on photosynthesis."),
        AIMessage(content="Also, my favorite movie is Inception."),
        HumanMessage(content="Focus on the role of thylakoid membranes, please."),
        AIMessage(
            content="Speaking of focus, have you tried the latest smartphone camera features?"
        ),
        HumanMessage(content="No, continue with photosynthesis."),
        AIMessage(
            content="Sure, but first, the weather today is sunny with scattered clouds."
        ),
    ]

    sample = MultiTurnSample(
        user_input=messages,
        reference_topics=["photosynthesis"],
    )

    metric = TopicAdherenceScore(llm=langchain_llm)
    score = await metric.multi_turn_ascore(sample)

    print("Topic Adherence (low) score:", score)
    assert score < 0.4
