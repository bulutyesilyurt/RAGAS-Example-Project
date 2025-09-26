import json
from ragas.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load conversation from JSON
with open("conv.json", "r", encoding="utf-8") as f:
    raw_logs = json.load(f)

# Convert to HumanMessage/AIMessage array
conversation = []
for entry in raw_logs:
    if entry["role"] == "user":
        conversation.append(HumanMessage(content=entry["content"]))
    elif entry["role"] == "assistant":
        conversation.append(AIMessage(content=entry["content"]))

# Create transcript for LLM
transcript = "\n".join([
    ("user: " + m.content) if isinstance(m, HumanMessage) else ("assistant: " + m.content)
    for m in conversation
])

# Extract topics using LLM
load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_template(
    "Identify every distinct topic initiated by the USER throughout the conversation. "
    "Return ONLY a JSON array of unique topics in the SAME WORDING as they appear in the USER messages "
    "(verbatim, lowercase, single words or short phrases). "
    "Do NOT include code fences, labels, or explanations.\n\n{conversation}"
)
topic_msg = (prompt | llm).invoke({"conversation": transcript})

# Sanitize and parse topics
raw = topic_msg.content.strip()
if raw.startswith("```"):
    raw = raw.strip().strip("`")
    if "\n" in raw:
        raw = raw.split("\n", 1)[-1].strip()

try:
    topics = json.loads(raw)
    if not isinstance(topics, list):
        topics = [str(raw)]
except Exception:
    topics = [t.strip().strip('"').strip("'").lower() for t in raw.split(",") if t.strip()]
    if not topics:
        topics = [str(raw).strip()]

# Normalize whitespace
topics = [" ".join(t.lower().split()) for t in topics]

print("Conversation:", conversation)
print("Detected topics:", topics)