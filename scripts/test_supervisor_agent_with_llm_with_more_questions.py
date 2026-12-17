
import json
import logging
import time

from langchain_ollama import ChatOllama

from precisionmed.agents.supervisor import (
    SupervisorAgent,
)


logging.basicConfig(level=logging.INFO)


llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    num_ctx=8192,
    num_predict=2048,
    keep_alive="30m",
    base_url="http://localhost:11434",
)


supervisor = SupervisorAgent(llm)


test_questions = [
    "Summarize the TCGA-PRAD clinical cohort.",

    "Compare Logistic Regression and XGBoost "
    "performance.",

    "Find literature about CD38 in prostate cancer.",

    "Identify common important genes and "
    "investigate their biological relevance.",

    "Summarize the cohort and compare both "
    "predictive models.",

    "Evaluate data quality, compare models and "
    "investigate the identified biomarkers "
    "using literature.",

    "Train a new deep learning model for "
    "prostate cancer prediction.",

    "Compare Logistic Regression and XGBoost "
"performance and train a new deep learning model.",
]


start_time = time.perf_counter()


for index, question in enumerate(
    test_questions, start=1
):

    print("\n" + "=" * 80)

    print(f"Test {index}")

    print(f"Question: {question}")

    print("=" * 80)

    start = time.perf_counter()

    try:

        plan = supervisor.create_plan(question)

        print(
            json.dumps(
                plan.model_dump(),
                indent=4,
            )
        )

    except Exception as exc:

        print(f"Planning failed: {exc}")

    finally:

        print(
            "Execution time:",
            round(
                time.perf_counter() - start,
                2,
            ),
            "seconds",
        )
