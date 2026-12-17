from typing import TypedDict, Literal, Any


class MLWorkflowState(TypedDict, total=False):

    question: str

    agent_response: str

    tool_results: list[dict[str, Any]]

    evaluations: list[dict[str, Any]]

    attempt_history: list[dict[str, Any]]

    retry_count: int

    feedback: str

    seen_tool_calls: list[str]

    validated_tool_results: dict[str, dict[str, Any]]

    status: Literal[
        "pending",
        "accepted",
        "retry",
        "failed"
    ]