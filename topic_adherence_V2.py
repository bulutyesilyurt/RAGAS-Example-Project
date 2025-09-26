import pytest
from ragas import MultiTurnSample
from ragas.metrics import TopicAdherenceScore
from topic_adherence_setup import conversation, topics


@pytest.mark.asyncio
async def test_topic_adherence_high(langchain_llm):

    sample = MultiTurnSample(
        user_input=conversation,
        reference_topics=topics,
    )

    metric = TopicAdherenceScore(llm=langchain_llm)
    score = await metric.multi_turn_ascore(sample)

    print("Topic Adherence (high) score:", score)
    assert score > 0.7
