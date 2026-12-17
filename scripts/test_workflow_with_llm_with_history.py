
import json
import logging
import time

from langchain_ollama import ChatOllama
from langchain_core.globals import set_debug

from precisionmed.agents.ml_agent import (
    build_ml_agent
)

from precisionmed.workflows.ml_workflow import (
    build_ml_workflow,
    run_ml_workflow
)


# ============================================================
# 1. Logging configuration
# ============================================================

logging.basicConfig(level=logging.INFO)
set_debug(False)


# ============================================================
# 2. Initialize LLM
# ============================================================

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    num_ctx=8192,
    num_predict=1024,
    keep_alive="30m",
    base_url="http://localhost:11434"
)


# ============================================================
# 3. Build ML Agent and Workflow
# ============================================================

agent = build_ml_agent(llm)

workflow = build_ml_workflow(agent)


# ============================================================
# 4. Research Questions
# ============================================================

research_questions = {

    1: (
        "Retrieve the held-out test performance "
        "of the XGBoost model. "
        "Use the model_performance tool. "
        "Report AUROC, F1 and balanced accuracy."
    ),

    2: (
        "How effectively does XGBoost predict high-grade "
        "prostate cancer using TCGA-PRAD gene expression "
        "data, and which 10 genes contribute most to "
        "its predictions? Report quantitative metrics, "
        "SHAP findings, source artifacts, and limitations."
    ),

    3: (
        "Compare Logistic Regression and XGBoost "
        "for predicting high-grade prostate cancer "
        "using TCGA-PRAD gene expression data. "
        "Compare their held-out test AUROC, F1 score, "
        "balanced accuracy, and top 5 important genes. "
        "Report source artifacts and limitations."
    ),

    4: (
        "Retrieve the association between molecular "
        "clusters and prostate cancer grade. Report "
        "cluster grade counts, grade distributions, "
        "available statistical tests, effect sizes, "
        "and scientific limitations."
    ),

    5: (
        "Retrieve the predictive importance and "
        "available annotations of CDH24 across "
        "both models."
    ),

    6: (
        "Identify the genes selected by both Logistic "
        "Regression and XGBoost. Compare their predictive "
        "importance, model-specific rankings, available "
        "annotations, source artifacts, and scientific "
        "limitations."
    )
}


# ============================================================
# 5. Select Research Question
# ============================================================

question_id = 6

question = research_questions[question_id]

print("\n" + "=" * 80)
print(f"RESEARCH QUESTION {question_id}")
print("=" * 80)

print(question)


# ============================================================
# 6. Execute ML Workflow
# ============================================================

start_time = time.perf_counter()

result = run_ml_workflow(
    workflow,
    question
)

elapsed = time.perf_counter() - start_time


# ============================================================
# 7. Attempt History
# ============================================================

print("\n" + "=" * 80)
print("ATTEMPT HISTORY")
print("=" * 80)

attempt_history = result.get("attempt_history") or []

for attempt in attempt_history:

    print("\n" + "-" * 70)

    print("Attempt:", attempt.get("attempt"))
    print("Status:", attempt.get("status"))

    # --------------------------------------------------------
    # Tool calls
    # --------------------------------------------------------

    print("\nTool calls:")

    tool_results = attempt.get("tool_results") or []

    if not tool_results:
        print("No tool calls recorded.")

    for tool in tool_results:

        print("\nTool:", tool.get("tool_name"))
        print("Arguments:", tool.get("arguments"))
        print("Tool call ID:", tool.get("tool_call_id"))

    # --------------------------------------------------------
    # Local evaluations
    # --------------------------------------------------------

    print("\nEvaluations:")

    evaluations = attempt.get("evaluations") or []

    if not evaluations:
        print("No evaluations recorded.")

    for evaluation in evaluations:

        print("\nTool:", evaluation.get("tool_name"))
        print("Status:", evaluation.get("status"))

        issues = evaluation.get("issues") or []

        if not issues:
            print("No issues detected.")

        for issue in issues:

            print(
                f"  [{issue.get('severity')}] "
                f"{issue.get('code')}: "
                f"{issue.get('message')}"
            )

    # --------------------------------------------------------
    # Attempt feedback
    # --------------------------------------------------------

    if attempt.get("feedback"):

        print("\nAttempt feedback:")

        print(
            json.dumps(
                attempt["feedback"],
                indent=2,
                default=str
            )
        )


# ============================================================
# 8. Final Agent Response
# ============================================================

print("\n" + "=" * 80)
print("FINAL AGENT RESPONSE")
print("=" * 80)

print("Status:", result.get("status", "unknown"))
print("Retries:", result.get("retry_count", 0))

print("\nAgent response:")

print(
    result.get(
        "agent_response",
        "No agent response available."
    )
)


# ============================================================
# 9. Final Evaluations
# ============================================================

print("\n" + "=" * 80)
print("FINAL EVALUATIONS")
print("=" * 80)

print(
    json.dumps(
        result.get("evaluations") or [],
        indent=2,
        default=str
    )
)


# ============================================================
# 10. Tool Calls from Last Attempt
# ============================================================

print("\n" + "=" * 80)
print("TOOL CALLS - LAST ATTEMPT")
print("=" * 80)

last_tool_results = result.get("tool_results") or []

if not last_tool_results:
    print("No tool calls recorded.")

for index, call in enumerate(last_tool_results, start=1):

    print(f"\nTool call {index}")

    print("Tool:", call.get("tool_name"))
    print("Arguments:", call.get("arguments"))
    print("Tool call ID:", call.get("tool_call_id"))


# ============================================================
# 11. Validated Unique Tool Results
# ============================================================

print("\n" + "=" * 80)
print("VALIDATED TOOL RESULTS")
print("=" * 80)

validated_tool_results = (
    result.get("validated_tool_results") or {}
)

print(
    "Validated unique signatures:",
    len(validated_tool_results)
)

for index, signature in enumerate(
    validated_tool_results,
    start=1
):

    print(f"{index}. {signature}")


# ============================================================
# 12. Final Workflow Feedback
# ============================================================

if result.get("feedback"):

    print("\n" + "=" * 80)
    print("FINAL WORKFLOW FEEDBACK")
    print("=" * 80)

    print(
        json.dumps(
            result["feedback"],
            indent=2,
            default=str
        )
    )


# ============================================================
# 13. Final Workflow Summary
# ============================================================

print("\n" + "=" * 80)
print("FINAL WORKFLOW SUMMARY")
print("=" * 80)

print("Research question ID:", question_id)
print("Question:", question)

print("Final status:", result.get("status", "unknown"))
print("Retries:", result.get("retry_count", 0))
print("Total recorded attempts:", len(attempt_history))

print(
    "Tool calls in last attempt:",
    len(last_tool_results)
)

print(
    "Validated unique tool results:",
    len(validated_tool_results)
)

print(f"Execution time: {elapsed:.2f} seconds")

print("=" * 80)
