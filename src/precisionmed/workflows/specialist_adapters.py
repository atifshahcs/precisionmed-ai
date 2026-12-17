
import logging
import time

from abc import ABC, abstractmethod

from precisionmed.schemas.agent_result import AgentTask

from precisionmed.schemas.research_state import (
    ResearchTask,
    SpecialistResult,
)

from precisionmed.workflows.ml_workflow import (
    run_ml_workflow,
)


logger = logging.getLogger(__name__)


class SpecialistAdapter(ABC):
    """Common interface for all specialist agents."""

    agent_name: str

    @abstractmethod
    def execute(
        self,
        task: ResearchTask,
    ) -> SpecialistResult:
        """Execute and normalize a specialist task."""
        raise NotImplementedError

    def run(
        self,
        task: ResearchTask,
    ) -> SpecialistResult:

        start = time.perf_counter()

        try:

            if task.agent != self.agent_name:
                raise ValueError(
                    f"Task assigned to {task.agent}, "
                    f"but adapter supports {self.agent_name}."
                )

            result = self.execute(task)

        except Exception as exc:

            logger.exception(
                "Specialist execution failed: %s",
                task.task_id,
            )

            result = SpecialistResult(
                task_id=task.task_id,
                agent=task.agent,
                action=task.action,
                status="failed",
                original_status="exception",
                errors=[
                    f"{type(exc).__name__}: {exc}"
                ],
            )

        result.execution_time_seconds = round(
            time.perf_counter() - start,
            4,
        )

        return result

class DataAdapter(SpecialistAdapter):
    """Adapter for the deterministic Data Agent."""

    agent_name = "data"

    def __init__(self, agent):

        self.agent = agent

    def execute(
        self,
        task: ResearchTask,
    ) -> SpecialistResult:

        # Convert research task into existing data task.
        agent_task = AgentTask(
            task_id=task.task_id,
            agent="data",
            action=task.action,
            question=task.question,
            parameters=task.parameters,
        )

        result = self.agent.run(agent_task)

        status_mapping = {
            "success": "accepted",
            "needs_revision": "needs_revision",
            "failed": "failed",
        }

        evaluations = []

        if result.evaluation is not None:

            evaluations.append(
                result.evaluation.model_dump()
            )

        return SpecialistResult(
            task_id=task.task_id,
            agent="data",
            action=task.action,
            status=status_mapping[result.status],
            original_status=result.status,
            results=result.results,
            evaluations=evaluations,
            errors=result.errors,
            limitations=result.limitations,
            attempts=result.attempts,
            retry_count=max(
                0, result.attempts - 1
            ),
            raw_result=result.model_dump(),
        )

class MLAdapter(SpecialistAdapter):
    """Adapter for the existing ML LangGraph workflow."""

    agent_name = "ml"

    def __init__(self, workflow):

        self.workflow = workflow

    def execute(
        self,
        task: ResearchTask,
    ) -> SpecialistResult:

        if task.action != "analyze":
            raise ValueError(
                f"Unsupported ML action: {task.action}"
            )

        result = run_ml_workflow(
            self.workflow,
            task.question,
        )

        original_status = result.get(
            "status", "failed"
        )

        status_mapping = {
            "accepted": "accepted",
            "retry": "needs_revision",
            "failed": "failed",
        }

        evaluations = result.get(
            "evaluations", []
        )

        errors = []
        limitations = []

        # Preserve evaluator errors and warnings.
        for evaluation in evaluations:

            for issue in evaluation.get(
                "issues", []
            ):

                message = (
                    f"{evaluation.get('tool_name', 'ml')}: "
                    f"{issue.get('message', '')}"
                )

                if issue.get("severity") == "error":

                    errors.append(message)

                elif issue.get("severity") == "warning":

                    limitations.append(message)

        if (
            original_status != "accepted"
            and result.get("feedback")
        ):

            errors.append(
                result["feedback"]
            )

        retry_count = result.get(
            "retry_count", 0
        )

        return SpecialistResult(
            task_id=task.task_id,
            agent="ml",
            action=task.action,
            status=status_mapping.get(
                original_status, "failed"
            ),
            original_status=original_status,
            response=result.get(
                "agent_response", ""
            ),
            results={
                "tool_results": result.get(
                    "tool_results", []
                ),
            },
            evaluations=evaluations,
            errors=list(dict.fromkeys(errors)),
            limitations=list(
                dict.fromkeys(limitations)
            ),
            attempts=retry_count + 1,
            retry_count=retry_count,
            attempt_history=result.get(
                "attempt_history", []
            ),
            raw_result=result,
        )

class LiteratureAdapter(SpecialistAdapter):
    """Adapter for the biomedical Literature Agent."""

    agent_name = "literature"

    def __init__(self, agent):

        self.agent = agent

    def execute(
        self,
        task: ResearchTask,
    ) -> SpecialistResult:

        if task.action != "search":
            raise ValueError(
                f"Unsupported literature action: {task.action}"
            )

        result = self.agent.run(
            task.question
        )

        status_mapping = {
            "accepted": "accepted",
            "insufficient_evidence":
                "insufficient_evidence",
            "failed": "failed",
        }

        evaluation = (
            result.evaluation.model_dump()
        )

        reasons = evaluation.get(
            "reasons", []
        )

        errors = (
            reasons
            if result.status != "accepted"
            else []
        )

        limitations = [
            "Literature relevance does not establish "
            "biological causality or clinical validity.",
            "Publication identifiers and relevance "
            "checks do not establish study quality.",
        ]

        if result.status == "accepted":
            limitations.extend(reasons)

        return SpecialistResult(
            task_id=task.task_id,
            agent="literature",
            action=task.action,
            status=status_mapping[result.status],
            original_status=result.status,
            results={
                "publications": [
                    publication.model_dump()
                    for publication
                    in result.publications
                ],
                "queries_used": result.queries_used,
                "publication_count": len(
                    result.publications
                ),
            },
            evaluations=[evaluation],
            errors=errors,
            limitations=limitations,
            attempts=result.attempts,
            retry_count=max(
                0, result.attempts - 1
            ),
            raw_result=result.model_dump(),
        )
