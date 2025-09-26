# RAGAS Example Project

This project is a workshop example that demonstrates various metrics of the **RAGAS** framework used for evaluating the quality of RAG (Retrieval-Augmented Generation) systems. The project is not a real test framework but contains example test files showing how to use RAGAS metrics.

## 📋 Contents

This project demonstrates the following RAGAS metrics:

- **Context Precision** - Measures how relevant the retrieved contexts are to the user's question
- **Context Recall** - Evaluates how well the retrieved contexts cover the reference answer
- **Faithfulness** - Checks how faithful the model's response is to the provided contexts
- **Factual Correctness** - Evaluates the factual accuracy of the model's response against reference facts
- **Response Relevancy** - Measures how relevant the model's response is to the user's question
- **Topic Adherence** - Evaluates how well multi-turn conversations stick to the topic

## 🚀 Installation

### 1. Clone the Project

```bash
git clone <repository-url>
cd RAGAS_Example_Project
```

### 2. Create Python Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up OpenAI API Key

The project uses OpenAI API. To set up your API key:

1. Create `.env` file:
```bash
# Create .env file
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

2. Edit `.env` file and add your actual API key:
```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

## 🔧 conftest.py Explanation

The `conftest.py` file provides global configuration for pytest:

- **Purpose**: Defines common fixtures to be used across all test files
- **langchain_llm fixture**: 
  - Loads OpenAI API key from `.env` file
  - Creates GPT-4 model as ChatOpenAI
  - Wraps it with LangchainLLMWrapper to make it compatible with RAGAS
  - Defined with session scope to be used across all tests

## 🧪 Running Test Files

### Run All Tests

```bash
pytest
```

### Run Specific Metric Tests

```bash
# Context Precision tests
pytest context_precision.py -v -s

# Context Recall tests
pytest context_recall.py -v -s

# Faithfulness tests
pytest faithfulness.py -v -s

# Factual Correctness tests
pytest factual_correctness.py -v -s

# Response Relevancy tests
pytest response_relevancy.py -v -s

# Topic Adherence tests
pytest topic_adherence.py -v -s

# Topic Adherence test with automated data generation
pytest topic_adherence_V2.py -v -s
```

### Run with Detailed Output

```bash
# Run all tests with detailed output
pytest -v -s

# Run a specific test function
pytest context_precision.py::test_context_precision_high -v -s
```

## 📊 Test Files Description

### 1. `context_precision.py`
- **Purpose**: Tests how relevant the retrieved contexts are to the user's question
- **Tests**: 
  - `test_context_precision_high`: Test with highly relevant contexts
  - `test_context_precision_low`: Test with low relevance contexts

### 2. `context_recall.py`
- **Purpose**: Evaluates how well the retrieved contexts cover the reference answer
- **Tests**:
  - `test_context_recall_high`: Test with high coverage
  - `test_context_recall_low`: Test with low coverage

### 3. `faithfulness.py`
- **Purpose**: Checks how faithful the model's response is to the provided contexts
- **Tests**:
  - `test_faithfulness_high`: Test with high faithfulness
  - `test_faithfulness_low`: Test with low faithfulness

### 4. `factual_correctness.py`
- **Purpose**: Evaluates the factual accuracy of the model's response against reference facts
- **Tests**:
  - `test_factual_correctness_high`: Test with high accuracy
  - `test_factual_correctness_low`: Test with low accuracy

### 5. `response_relevancy.py`
- **Purpose**: Measures how relevant the model's response is to the user's question
- **Tests**:
  - `test_response_relevancy_high`: Test with high relevancy
  - `test_response_relevancy_low`: Test with low relevancy

### 6. `topic_adherence.py`
- **Purpose**: Evaluates how well multi-turn conversations stick to the topic
- **Tests**:
  - `test_topic_adherence_high`: Test with topic-focused conversation
  - `test_topic_adherence_low`: Test with topic drift

### 7. `topic_adherence_V2.py` (Advanced Version)
- **Purpose**: Topic adherence test with automated data generation
- **Features**:
  - Loads conversation data from `conv.json` file
  - Performs automatic topic extraction with `topic_adherence_setup.py`
  - Uses LLM to automatically detect topics in the conversation

## 📁 File Structure

```
RAGAS_Example_Project/
├── conftest.py                # Pytest configuration and LLM fixture
├── requirements.txt           # Python dependencies
├── .env                       # OpenAI API key (needs to be created)
├── conv.json                  # Sample conversation data
├── topic_adherence_setup.py   # Helper for automatic topic extraction
├── context_precision.py       # Context Precision metric tests
├── context_recall.py          # Context Recall metric tests
├── factual_correctness.py     # Factual Correctness metric tests
├── faithfulness.py            # Faithfulness metric tests
├── response_relevancy.py      # Response Relevancy metric tests
├── topic_adherence.py         # Topic Adherence metric tests
└── topic_adherence_V2.py      # Advanced Topic Adherence test
```

## ⚠️ Important Notes

1. **API Cost**: These tests use OpenAI API and can be costly
2. **Test Data**: All test data is for example purposes, not real production data
3. **Dependencies**: All packages in `requirements.txt` must be installed
4. **API Key**: A valid OpenAI API key must be present in the `.env` file

## 🔍 Troubleshooting

### Common Errors

1. **API Key Error**:
   ```
   RuntimeError: OPENAI_API_KEY is not set
   ```
   **Solution**: Make sure you have a valid API key in the `.env` file

2. **Dependency Error**:
   ```
   ModuleNotFoundError: No module named 'ragas'
   ```
   **Solution**: Run `pip install -r requirements.txt` command

3. **Pytest Error**:
   ```
   pytest: command not found
   ```
   **Solution**: Make sure you have activated the virtual environment

## 📚 About RAGAS

RAGAS (RAG Assessment) is a framework designed to evaluate the quality of RAG systems. This project is designed to learn and understand the basic metrics of RAGAS.

For more information: [RAGAS GitHub](https://github.com/explodinggradients/ragas)

## 🤝 Contributing

This project is for educational purposes. You can use these examples as a basis for testing your own RAG systems.

## 📄 License

This project is for educational purposes and is open source.
