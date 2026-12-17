import json

from precisionmed.agents.ml_agent import (
    build_ml_agent
)

from precisionmed.workflows.ml_workflow import (
    build_ml_workflow,
    run_ml_workflow
)

from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    num_ctx=8192,
    num_predict=1024,
    keep_alive="30m",
    base_url="http://localhost:11434"
)

import logging
import time

from langchain_core.globals import set_debug

logging.basicConfig(level=logging.INFO)
set_debug(False)

start_time = time.perf_counter()

agent = build_ml_agent(llm)

workflow = build_ml_workflow(agent)


## Research question 1:

# question = ("""
#     Retrieve the held-out test performance
#     of the XGBoost model.
#     Use the model_performance tool.
#     Report AUROC, F1 and balanced accuracy.
#     """)

## Researh question 2:
# question = (
#     "How effectively does XGBoost predict high-grade "
#     "prostate cancer using TCGA-PRAD gene expression "
#     "data, and which 10 genes contribute most to "
#     "its predictions? Report quantitative metrics, "
#     "SHAP findings, source artifacts, and limitations."
# )

## Researh question 3:
# question = (
#     "Compare Logistic Regression and XGBoost "
#     "for predicting high-grade prostate cancer "
#     "using TCGA-PRAD gene expression data. "
#     "Compare their held-out test AUROC, F1 score, "
#     "balanced accuracy, and top 5 important genes. "
#     "Report source artifacts and limitations."
# )
## Researh question 4:

# question = (
#     "Retrieve the association between molecular "
#     "clusters and prostate cancer grade. Report "
#     "cluster grade counts, grade distributions, "
#     "available statistical tests, effect sizes, "
#     "and scientific limitations."
# )

## REsearch question 5:
# question = (
#     "Retrieve the predictive importance and "
#     "available annotations of CDH24 across "
#     "both models."
# )
## REsearch question 6:
question = (
    "Retrieve the association between molecular "
    "clusters and prostate cancer grade. Report "
    "cluster grade counts, grade distributions, "
    "available statistical tests, effect sizes, "
    "and scientific limitations."
)

result = run_ml_workflow(
    workflow,
    question
)

print("Status:", result["status"])

print("Retries:", result["retry_count"])

print("\nAgent response:")
print(result["agent_response"])

print("\nEvaluations:")
print(
    json.dumps(
        result["evaluations"],
        indent=2
    )
)

print("\nTool calls (last attempt):")
for call in result.get("tool_results", []):
    print(call["tool_name"], call["arguments"], call["tool_call_id"])
print("Validated unique signatures:", len(result.get("validated_tool_results", {})))
if result.get("feedback"):
    print("Feedback:", result["feedback"])

elapsed = time.perf_counter() - start_time

print(f"Execution time: {elapsed:.2f} seconds")