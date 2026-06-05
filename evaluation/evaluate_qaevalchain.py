
"""
@author: dak
"""

# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------

"""
QAEvalChain evaluation script for InsightForge.

Run from the project root:
    python evaluation/evaluate_qaevalchain.py

Expected project structure:
    app.py
    agents/agents.py
    rag/Build_FAISS_Index_RAG2.py
    sales_data.csv
    faiss_index/
    evaluation/evaluate_qaevalchain.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq

try:
    # Works in many LangChain 0.2 / 0.3 environments
    from langchain.evaluation.qa import QAEvalChain
except ImportError:
    # Fallback for some LangChain installations
    from langchain.evaluation import QAEvalChain


# ------------------------------------------------------------
# 1. Project path setup
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env or environment variables.")


# ------------------------------------------------------------
# 2. Import the existing compiled workflow
# ------------------------------------------------------------

from agents.agents import workflow


# ------------------------------------------------------------
# 3. Define evaluator LLM
# ------------------------------------------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=GROQ_API_KEY,
)

eval_chain = QAEvalChain.from_llm(llm)


# ------------------------------------------------------------
# 4. Define evaluation questions and reference answers
# ------------------------------------------------------------
# These reference answers are based on the shared sales_data.csv.
# They intentionally contain concrete expected values so QAEvalChain
# can compare the workflow output against a known target.

examples = [
    {
        "query": "What is the total sales volume in the dataset?",
        "answer": "The total sales volume is 1,383,220 across 2,500 transactions."
    },
    {
        "query": "Which product has the highest total sales?",
        "answer": "Widget A has the highest total sales, with total sales of 375,235."
    },
    {
        "query": "Which region has the highest total sales?",
        "answer": "The West region has the highest total sales, with 361,383."
    },
    {
        "query": "What is the average sales value per transaction?",
        "answer": "The average sales value per transaction is 553.29."
    },
    {
        "query": "Which product has the highest average customer satisfaction?",
        "answer": "Widget D has the highest average customer satisfaction, with an average score of approximately 3.07."
    },
    {
        "query": "What were total sales in 2026?",
        "answer": "Total sales in 2026 were 206,175."
    },
    {
        "query": "What was the best sales quarter in the dataset?",
        "answer": "The best sales quarter was 2022Q3, with total sales of 54,719."
    },
    {
        "query": "What are total sales for Widget A in the North region?",
        "answer": "Total sales for Widget A in the North region were 90,965."
    },
    {
        "query": "What was the average sales value for Widget C in 2024?",
        "answer": "The average sales value for Widget C in 2024 was approximately 538.41."
    },
    {
        "query": "Which gender group has higher average customer satisfaction?",
        "answer": "Female customers have higher average satisfaction, with an average score of approximately 3.05 compared with approximately 3.00 for male customers."
    },
]


# ------------------------------------------------------------
# 5. Helper to invoke the existing workflow
# ------------------------------------------------------------

def run_workflow(question: str) -> str:
    """Run one question through the existing LangGraph workflow."""

    result = workflow.invoke({
        "user_input": question,
        "response": "",
        "classification": "",
        "analysis_method": "",
        "sales_data_result": "",
        "forecast_result": "",
        "analysis_response": "",
        "summary": "",
        "error": "",
    })

    return result.get("response", "")


# ------------------------------------------------------------
# 6. Generate predictions
# ------------------------------------------------------------

predictions = []

for i, example in enumerate(examples, start=1):
    question = example["query"]
    print(f"\n[{i}/{len(examples)}] Running workflow for question:")
    print(question)

    prediction_text = run_workflow(question)

    predictions.append({
        "result": prediction_text
    })

    print("Prediction:")
    print(prediction_text)


# ------------------------------------------------------------
# 7. Evaluate predictions with QAEvalChain
# ------------------------------------------------------------

graded_outputs = eval_chain.evaluate(
    examples,
    predictions,
    question_key="query",
    answer_key="answer",
    prediction_key="result",
)


# ------------------------------------------------------------
# 8. Print readable evaluation report
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("QAEvalChain Evaluation Report")
print("=" * 80)

correct_count = 0

for i, (example, prediction, grade) in enumerate(
    zip(examples, predictions, graded_outputs),
    start=1
):
    grade_text = str(grade)

    if "CORRECT" in grade_text.upper() and "INCORRECT" not in grade_text.upper():
        correct_count += 1

    print(f"\nQuestion {i}:")
    print(example["query"])
    print("\nReference answer:")
    print(example["answer"])
    print("\nWorkflow prediction:")
    print(prediction["result"])
    print("\nQAEvalChain grade:")
    print(grade)
    print("-" * 80)

print(f"\nApproximate correct count: {correct_count}/{len(examples)}")
print("Note: QAEvalChain grading is LLM-based, so review borderline cases manually.")
