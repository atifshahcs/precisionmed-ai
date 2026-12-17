import json
import logging
import time

from pathlib import Path
from collections import Counter

from langchain_ollama import ChatOllama
from langchain_core.globals import set_debug

from precisionmed.agents.ml_agent import build_ml_agent
from precisionmed.workflows.ml_workflow import (
    build_ml_workflow,
    run_ml_workflow,
)


# ============================================================
# Configuration
# ============================================================

logging.basicConfig(level=logging.INFO)
set_debug(False)

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    num_ctx=8192,
    num_predict=1024,
    keep_alive="30m",
    base_url="http://localhost:11434",
)


# ============================================================
# Initialize agent and workflow
# ============================================================

agent = build_ml_agent(llm)
workflow = build_ml_workflow(agent)


# ============================================================
# Run evaluation tests
# ============================================================

all_results = []
total_start_time = time.perf_counter()

test_questions = [
    {
        "id": 1,
        "name": "Cross-validation",
        "area": "Model Evaluation",
        "question": (
            "Compare the cross-validation performance of Logistic Regression "
            "and XGBoost using the saved training evaluation results."
        ),
    },
    {
        "id": 2,
        "name": "Common important genes",
        "area": "Feature Importance and Gene Analysis",
        "question": (
            "Identify the common genes among the top 20 important genes "
            "of Logistic Regression and XGBoost. "
            "Report the overlap count and Jaccard similarity."
        ),
    },
    {
        "id": 3,
        "name": "Gene details",
        "area": "Gene-Level Interpretation",
        "question": (
            "Retrieve the predictive importance and available annotations "
            "of CDH24 across both models."
        ),
    },
    {
        "id": 4,
        "name": "PCA analysis",
        "area": "Dimensionality Reduction",
        "question": (
            "Summarize the first 10 principal components, their contributing "
            "genes and their associations with prostate cancer grade."
        ),
    },
    {
        "id": 5,
        "name": "Clustering analysis",
        "area": "Unsupervised Learning",
        "question": (
            "Retrieve the five best K-means clustering configurations, "
            "their silhouette scores, stability and associations "
            "with prostate cancer grade."
        ),
    },
    {
        "id": 6,
        "name": "Clustering comparison",
        "area": "Clustering and Molecular Interpretation",
        "question": (
            "Compare K-means and hierarchical clustering, report their "
            "agreement and identify genes distinguishing molecular clusters."
        ),
    },
]

for test in test_questions:

    start_time = time.perf_counter()

    print("\n" + "=" * 80)
    print(f"Test {test['id']}: {test['name']}")
    print(f"Evaluation area: {test['area']}")
    print(f"Question: {test['question']}")
    print("=" * 80)

    try:

        result = workflow.invoke({
            "question": test["question"]
        })

        elapsed = time.perf_counter() - start_time

        # ----------------------------------------------------
        # Workflow status
        # ----------------------------------------------------

        print("\nStatus:", result.get("status"))
        print("Retries:", result.get("retry_count", 0))

        # ----------------------------------------------------
        # Agent response
        # ----------------------------------------------------

        print("\nAgent response:")
        print(result.get("agent_response", ""))

        # ----------------------------------------------------
        # Evaluations
        # ----------------------------------------------------

        print("\nEvaluations:")
        print(
            json.dumps(
                result.get("evaluations", []),
                indent=2,
                default=str,
            )
        )

        # ----------------------------------------------------
        # Tool calls
        # ----------------------------------------------------

        print("\nTool calls (last attempt):")

        tool_results = result.get("tool_results", [])

        for call in tool_results:
            print(
                call.get("tool_name"),
                call.get("arguments"),
                call.get("tool_call_id"),
            )

        validated_count = len(
            result.get("validated_tool_results", {})
        )

        print("Validated unique signatures:", validated_count)

        # ----------------------------------------------------
        # Feedback
        # ----------------------------------------------------

        if result.get("feedback"):
            print("\nFeedback:", result["feedback"])

        print(f"\nExecution time: {elapsed:.2f} seconds")

        # ----------------------------------------------------
        # Store test result
        # ----------------------------------------------------

        all_results.append({
            "test_id": test["id"],
            "test_name": test["name"],
            "evaluation_area": test["area"],
            "question": test["question"],
            "status": result.get("status"),
            "retry_count": result.get("retry_count", 0),
            "agent_response": result.get("agent_response", ""),
            "evaluations": result.get("evaluations", []),
            "tool_results": tool_results,
            "validated_unique_signatures": validated_count,
            "feedback": result.get("feedback"),
            "execution_time_seconds": round(elapsed, 2),
        })

    except Exception as e:

        elapsed = time.perf_counter() - start_time

        print(f"\nTest failed: {e}")

        all_results.append({
            "test_id": test["id"],
            "test_name": test["name"],
            "evaluation_area": test["area"],
            "question": test["question"],
            "status": "error",
            "error": str(e),
            "execution_time_seconds": round(elapsed, 2),
        })


# ============================================================
# Evaluation summary
# ============================================================

total_elapsed = time.perf_counter() - total_start_time

status_counts = Counter(
    result["status"] for result in all_results
)

total_tests = len(all_results)
accepted_tests = status_counts.get("accepted", 0)

total_retries = sum(
    result.get("retry_count", 0)
    for result in all_results
)

acceptance_rate = (
    accepted_tests / total_tests * 100
    if total_tests else 0
)

summary = {
    "model": "llama3.1:8b",
    "total_tests": total_tests,
    "accepted_tests": accepted_tests,
    "status_counts": dict(status_counts),
    "acceptance_rate": round(acceptance_rate, 2),
    "total_retries": total_retries,
    "total_execution_time_seconds": round(total_elapsed, 2),
    "average_execution_time_seconds": round(
        total_elapsed / total_tests, 2
    ) if total_tests else 0,
}

print("\n" + "=" * 80)
print("FINAL EVALUATION SUMMARY")
print("=" * 80)

print(json.dumps(summary, indent=2))


# ============================================================
# Individual test summary
# ============================================================

print("\nIndividual test results:\n")

for result in all_results:

    print(
        f"Test {result['test_id']} | "
        f"{result['test_name']} | "
        f"Status: {result['status']} | "
        f"Retries: {result.get('retry_count', 'N/A')} | "
        f"Time: {result['execution_time_seconds']:.2f}s"
    )


# ============================================================
# Save evaluation results
# ============================================================

output_dir = Path("evaluation/results")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "ml_agent_evaluation.json"

with output_file.open("w", encoding="utf-8") as f:

    json.dump(
        {
            "summary": summary,
            "results": all_results,
        },
        f,
        indent=2,
        default=str,
        ensure_ascii=False,
    )

print(f"\nResults saved to: {output_file}")