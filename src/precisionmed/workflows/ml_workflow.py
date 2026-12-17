import json
from copy import deepcopy

from typing import Any

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from precisionmed.tools.ml_tools import ML_TOOLS

from precisionmed.agents.ml_agent import (
    run_ml_agent,
)

from precisionmed.evaluators.ml_evaluator import (
    MLEvaluator,
)

from precisionmed.schemas.ml_evaluation import (
    EvaluationIssue,
    MLEvaluationResult,
)

from precisionmed.schemas.ml_state import (
    MLWorkflowState,
)


from precisionmed.evaluators.ml_response_evaluator import MLResponseEvaluator

MAX_RETRIES = 2


def parse_tool_content(content: Any) -> Any:
    """Deserialize structured tool output."""

    if isinstance(content, (dict, list)):
        return content

    if isinstance(content, str):

        try:
            return json.loads(content)

        except json.JSONDecodeError:
            return content

    return content


def extract_tool_results(
    agent_result: dict
) -> list[dict]:

    tool_calls = {}
    results = []

    for message in agent_result.get("messages", []):

        if isinstance(message, AIMessage):

            for call in message.tool_calls:

                tool_calls[call["id"]] = {
                    "name": call["name"],
                    "args": call.get("args", {}),
                }

        elif isinstance(message, ToolMessage):

            call = tool_calls.get(
                message.tool_call_id, {}
            )

            results.append({
                "tool_name": (
                    message.name
                    or call.get("name")
                    or "unknown"
                ),

                "tool_call_id": message.tool_call_id,

                "arguments": call.get("args", {}),

                "result": parse_tool_content(
                    message.content
                ),

                "execution_status": getattr(
                    message, "status", "success"
                ),
            })

    return results


def tool_call_signature(
    tool_result: dict
) -> str:

    arguments = tool_result["arguments"]
    tool = next((t for t in ML_TOOLS if t.name == tool_result["tool_name"]), None)
    if tool is not None and hasattr(tool.args_schema, "model_validate"):
        try:
            arguments = tool.args_schema.model_validate(arguments).model_dump()
        except (ValueError, TypeError):
            pass  # Preserve invalid arguments for diagnostics.
    return json.dumps(
        {"tool_name": tool_result["tool_name"], "arguments": arguments},
        sort_keys=True, default=str,
    )


def evaluate_tool_result(
    evaluator: MLEvaluator,
    tool_result: dict,
    retry_count: int
) -> MLEvaluationResult:

    tool_name = tool_result["tool_name"]

    if tool_result["execution_status"] == "error":

        return MLEvaluationResult(
            status="failed",
            tool_name=tool_name,
            retry_count=retry_count,
            issues=[
                EvaluationIssue(
                    code="TOOL_EXECUTION_ERROR",
                    severity="error",
                    message=str(
                        tool_result["result"]
                    ),
                    retryable=False
                )
            ]
        )

    return evaluator.evaluate(
        tool_name=tool_name,
        result=tool_result["result"],
        retry_count=retry_count
    )

def build_ml_execution_node(agent):

    def execute_ml_agent(
        state: MLWorkflowState
    ) -> dict:

        question = state["question"]

        feedback = state.get("feedback", "")

        if feedback:

            question += (
                "\n\nPrevious attempt failed validation."
                "\nCorrective feedback:\n"
                + feedback
                + "\nRetry failed evidence retrieval when necessary; reuse successful evidence within this attempt."
                + "\nDo not invent missing results."
            )

        try:

            result = run_ml_agent(
                agent,
                question
            )

            messages = result.get(
                "messages", []
            )

            response = (
                messages[-1].content
                if messages else ""
            )

            tool_results = extract_tool_results(
                result
            )

            return {
                "agent_response": str(response),
                "tool_results": tool_results,
                "status": "pending"
            }

        except Exception as exc:

            return {
                "agent_response": "",
                "tool_results": [],
                "feedback": (
                    f"Agent execution failed: {exc}"
                ),
                "status": "failed"
            }

    return execute_ml_agent

def build_ml_evaluation_node(
    evaluator: MLEvaluator
):

    response_evaluator = MLResponseEvaluator(max_retries=evaluator.max_retries)

    def evaluate_ml_agent(
        state: MLWorkflowState
    ) -> dict:

        retry_count = state.get(
            "retry_count", 0
        )

        tool_results = state.get(
            "tool_results", []
        )

        history = list(
            state.get("attempt_history", [])
        )

        seen_calls = set(
            state.get("seen_tool_calls", [])
        )

        cache = deepcopy(state.get("validated_tool_results", {}))
        evaluations = []
        corrective_feedback = []

        if not tool_results:

            evaluations.append(
                MLEvaluationResult(
                    status="failed",
                    tool_name="ml_agent",
                    retry_count=retry_count,
                    issues=[
                        EvaluationIssue(
                            code="NO_TOOL_RESULTS",
                            severity="error",
                            message=(
                                "Agent returned no "
                                "computational evidence."
                            )
                        )
                    ]
                )
            )

        for tool_result in tool_results:

            signature = tool_call_signature(
                tool_result
            )

            cached = cache.get(signature)
            if (
                cached is not None
                and tool_result["execution_status"] == "success"
                and json.dumps(cached["result"], sort_keys=True, default=str)
                == json.dumps(tool_result["result"], sort_keys=True, default=str)
            ):
                evaluation = MLEvaluationResult.model_validate(cached["evaluation"])
                evaluation.retry_count = retry_count
                evaluation.issues.append(EvaluationIssue(
                    code="REPEATED_VALIDATED_RESULT",
                    severity="warning",
                    message="Identical successful evidence already validated; reused validation."
                ))
            else:
                evaluation = evaluate_tool_result(
                    evaluator=evaluator,
                    tool_result=tool_result,
                    retry_count=retry_count
                )
                if evaluation.passed:
                    cache[signature] = {
                        "result": deepcopy(tool_result["result"]),
                        "evaluation": evaluation.model_dump(),
                    }
                else:
                    cache.pop(signature, None)

            seen_calls.add(signature)

            evaluations.append(evaluation)

        if evaluations and all(e.passed for e in evaluations):
            evaluations.append(response_evaluator.evaluate(
                question=state["question"], response=state.get("agent_response", ""),
                tool_results=tool_results, tool_evaluations=[e.model_dump() for e in evaluations],
                retry_count=retry_count,
            ))

        statuses = [
            evaluation.status
            for evaluation in evaluations
        ]

        if "failed" in statuses:

            status = "failed"

        elif "retry" in statuses:

            status = "retry"

        else:

            status = "accepted"

        for evaluation in evaluations:

            for issue in evaluation.issues:

                if issue.severity == "error":

                    corrective_feedback.append(
                        f"{evaluation.tool_name}: "
                        f"{issue.message}. "
                        f"{issue.corrective_action or ''}"
                    )

        serialized_evaluations = [
            evaluation.model_dump()
            for evaluation in evaluations
        ]

        history.append({
            "attempt": retry_count + 1,
            "agent_response": state.get("agent_response", ""),
            "status": status,
            "tool_results": tool_results,
            "evaluations": serialized_evaluations,
        })

        return {
            "evaluations": serialized_evaluations,
            "attempt_history": history,
            "seen_tool_calls": sorted(seen_calls),
            "validated_tool_results": cache,
            "feedback": "\n".join(
                corrective_feedback
            ),
            "status": status
        }

    return evaluate_ml_agent

def route_after_execution(
    state: MLWorkflowState
) -> str:

    if state.get("status") == "failed":
        return "failed"

    return "evaluate"


def route_after_evaluation(
    state: MLWorkflowState
) -> str:

    status = state.get("status")

    if status == "accepted":
        return "accepted"

    if (
        status == "retry"
        and state.get("retry_count", 0)
        < MAX_RETRIES
    ):
        return "retry"

    return "failed"


def prepare_retry(
    state: MLWorkflowState
) -> dict:

    return {
        "retry_count": (
            state.get("retry_count", 0) + 1
        ),
        "status": "pending"
    }


def finalize_failure(
    state: MLWorkflowState
) -> dict:

    return {
        "status": "failed"
    }

def build_ml_workflow(agent):

    evaluator = MLEvaluator(
        max_retries=MAX_RETRIES
    )

    workflow = StateGraph(
        MLWorkflowState
    )

    workflow.add_node(
        "execute_ml_agent",
        build_ml_execution_node(agent)
    )

    workflow.add_node(
        "evaluate_ml_agent",
        build_ml_evaluation_node(evaluator)
    )

    workflow.add_node(
        "prepare_retry",
        prepare_retry
    )

    workflow.add_node(
        "finalize_failure",
        finalize_failure
    )

    workflow.add_edge(
        START,
        "execute_ml_agent"
    )

    workflow.add_conditional_edges(
        "execute_ml_agent",
        route_after_execution,
        {
            "evaluate": "evaluate_ml_agent",
            "failed": "finalize_failure"
        }
    )

    workflow.add_conditional_edges(
        "evaluate_ml_agent",
        route_after_evaluation,
        {
            "accepted": END,
            "retry": "prepare_retry",
            "failed": "finalize_failure"
        }
    )

    workflow.add_edge(
        "prepare_retry",
        "execute_ml_agent"
    )

    workflow.add_edge(
        "finalize_failure",
        END
    )

    return workflow.compile()


def run_ml_workflow(
    workflow,
    question: str
) -> dict:

    return workflow.invoke(
        {
            "question": question,
            "retry_count": 0,
            "attempt_history": [],
            "seen_tool_calls": [],
            "validated_tool_results": {},
            "feedback": "",
            "status": "pending"
        },
        config={
            "recursion_limit": 20
        }
    )