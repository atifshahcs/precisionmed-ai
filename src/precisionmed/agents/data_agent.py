
import logging
import time

from precisionmed.tools.data_tools import (
    get_cohort_summary,
    get_clinical_summary,
    get_data_quality_report,
    get_gene_annotation,
    get_gene_expression_summary,
)

from precisionmed.schemas.agent_result import (
    AgentTask,
    AgentResult,
    ToolResult,
)

from precisionmed.evaluators.data_evaluator import (
    DataEvaluator,
)


logger = logging.getLogger(__name__)


class DataAgent:
    """Biomedical data retrieval and validation agent."""

    def __init__(self):

        self.evaluator = DataEvaluator()

        self.tools = {
            "cohort_summary": get_cohort_summary,
            "clinical_summary": get_clinical_summary,
            "data_quality": get_data_quality_report,
            "gene_annotation": get_gene_annotation,
            "gene_expression": get_gene_expression_summary,
        }

    def available_actions(self) -> list[str]:

        return list(self.tools.keys())

    def run(self, task: AgentTask) -> AgentResult:

        start = time.perf_counter()

        result = AgentResult(
            task_id=task.task_id,
            agent="data",
            action=task.action,
            status="failed",
        )

        try:

            if task.agent != "data":
                raise ValueError(
                    "Task is not assigned to DataAgent."
                )

            if task.action not in self.tools:
                raise ValueError(
                    f"Unsupported action: {task.action}. "
                    f"Available: {self.available_actions()}"
                )

            tool = self.tools[task.action]

            logger.info(
                "DataAgent executing %s",
                tool.__name__,
            )

            try:

                data = tool(**task.parameters)

            except Exception as exc:

                result.tool_calls.append(
                    ToolResult(
                        tool_name=tool.__name__,
                        success=False,
                        error=str(exc),
                    )
                )

                raise

            result.tool_calls.append(
                ToolResult(
                    tool_name=tool.__name__,
                    success=True,
                    data=data,
                )
            )

            result.results = data

            # Local evaluation
            evaluation = self.evaluator.evaluate(
                action=task.action,
                results=data,
            )

            result.evaluation = evaluation

            if evaluation.passed:

                result.status = "success"

            else:

                result.status = "needs_revision"
                result.errors = evaluation.issues

            # Preserve scientific limitations
            if data.get("limitation"):
                result.limitations.append(
                    data["limitation"]
                )

            if task.action == "gene_expression":

                result.limitations.append(
                    "Expression summaries are descriptive "
                    "and do not establish statistical "
                    "significance or causality."
                )

                result.limitations.append(
                    "Statistics describe the full clinical "
                    "cohort, not independent validation data."
                )

        except Exception as exc:

            logger.exception(
                "DataAgent execution failed"
            )

            result.status = "failed"
            result.errors.append(str(exc))

        finally:

            result.execution_time_seconds = round(
                time.perf_counter() - start,
                4,
            )

        return result
