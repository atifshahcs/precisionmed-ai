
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


question = (
    "Compare Logistic Regression and XGBoost "
    "for high-grade prostate cancer prediction, "
    "identify their common important genes, "
    "and investigate the biological relevance "
    "of these genes using scientific literature."
)


start_time = time.perf_counter()


plan = supervisor.create_plan(question)


print(
    json.dumps(
        plan.model_dump(),
        indent=4,
    )
)


print(
    "\nPlanning time:",
    round(
        time.perf_counter() - start_time,
        2,
    ),
    "seconds",
)
