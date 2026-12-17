
from unittest.mock import Mock

from precisionmed.schemas.research_state import (
    ResearchTask,
    SpecialistResult,
)

from precisionmed.agents.supervisor import (
    ResearchPlan,
)

from precisionmed.workflows.research_workflow import (
    build_research_workflow,
    run_research_workflow,
)


def make_task(
    task_id,
    agent,
    action,
    depends_on=None,
):

    return ResearchTask(
        task_id=task_id,
        agent=agent,
        action=action,
        question=f"Execute {task_id}",
        depends_on=depends_on or [],
    )


def make_plan(
    tasks,
    status="supported",
    limitations=None,
):

    return ResearchPlan(
        status=status,
        reasoning="Test research plan.",
        limitations=limitations or [],
        tasks=tasks,
    )


def make_adapter(
    status="accepted",
    results=None,
):

    adapter = Mock()

    def execute(task):

        return SpecialistResult(
            task_id=task.task_id,
            agent=task.agent,
            action=task.action,
            status=status,
            original_status=status,
            results=results or {},
        )

    adapter.run.side_effect = execute

    return adapter


def setup_workflow(
    plan,
    data=None,
    ml=None,
    literature=None,
):

    supervisor = Mock()

    supervisor.create_plan.return_value = (
        plan
    )

    data = (
        data if data is not None
        else make_adapter()
    )

    ml = (
        ml if ml is not None
        else make_adapter()
    )

    literature = (
        literature if literature is not None
        else make_adapter()
    )

    workflow = build_research_workflow(
        supervisor,
        data,
        ml,
        literature,
    )

    return workflow, data, ml, literature


def test_single_data_task():

    plan = make_plan([
        make_task(
            "T1",
            "data",
            "cohort_summary",
        )
    ])

    workflow, data, ml, literature = (
        setup_workflow(plan)
    )

    result = run_research_workflow(
        workflow,
        "Summarize cohort.",
    )

    assert result["status"] == (
        "ready_for_validation"
    )

    assert result["completed_tasks"] == ["T1"]

    data.run.assert_called_once()

    ml.run.assert_not_called()

    literature.run.assert_not_called()


def test_ml_to_literature_dependency():

    plan = make_plan([
        make_task("T1", "ml", "analyze"),
        make_task(
            "T2",
            "literature",
            "search",
            depends_on=["T1"],
        ),
    ])

    ml_adapter = make_adapter(
        results={
            "common_genes": [
                "GENE_A",
                "GENE_B",
            ]
        }
    )

    workflow, _, ml, literature = (
        setup_workflow(
            plan,
            ml=ml_adapter,
        )
    )

    result = run_research_workflow(
        workflow,
        "Identify and investigate genes.",
    )

    assert result["completed_tasks"] == [
        "T1",
        "T2",
    ]

    literature_task = (
        literature.run.call_args.args[0]
    )

    assert "GENE_A" in literature_task.question

    assert "GENE_B" in literature_task.question

    assert "T1" in result[
        "dependency_context"
    ]["T2"]


def test_all_three_specialists():

    plan = make_plan([
        make_task(
            "T1",
            "data",
            "data_quality",
        ),
        make_task(
            "T2",
            "ml",
            "analyze",
        ),
        make_task(
            "T3",
            "literature",
            "search",
            depends_on=["T2"],
        ),
    ])

    workflow, data, ml, literature = (
        setup_workflow(plan)
    )

    result = run_research_workflow(
        workflow,
        "Integrated research question.",
    )

    assert len(result["completed_tasks"]) == 3

    assert result["status"] == (
        "ready_for_validation"
    )

    data.run.assert_called_once()

    ml.run.assert_called_once()

    literature.run.assert_called_once()


def test_failed_dependency_skips_task():

    plan = make_plan([
        make_task("T1", "ml", "analyze"),
        make_task(
            "T2",
            "literature",
            "search",
            depends_on=["T1"],
        ),
    ])

    workflow, _, _, literature = (
        setup_workflow(
            plan,
            ml=make_adapter(status="failed"),
        )
    )

    result = run_research_workflow(
        workflow,
        "Investigate genes.",
    )

    assert result["failed_tasks"] == ["T1"]

    assert result["skipped_tasks"] == ["T2"]

    assert result["status"] == "failed"

    literature.run.assert_not_called()


def test_independent_task_survives_failure():

    plan = make_plan([
        make_task("T1", "ml", "analyze"),
        make_task(
            "T2",
            "data",
            "cohort_summary",
        ),
    ])

    workflow, data, _, _ = (
        setup_workflow(
            plan,
            ml=make_adapter(status="failed"),
        )
    )

    result = run_research_workflow(
        workflow,
        "Compare models and summarize cohort.",
    )

    assert result["status"] == "partial"

    assert result["completed_tasks"] == ["T2"]

    data.run.assert_called_once()


def test_unsupported_request():

    plan = make_plan(
        [],
        status="unsupported",
        limitations=[
            "Model training is unsupported."
        ],
    )

    workflow, data, ml, literature = (
        setup_workflow(plan)
    )

    result = run_research_workflow(
        workflow,
        "Train a new model.",
    )

    assert result["status"] == "unsupported"

    assert result["limitations"]

    data.run.assert_not_called()

    ml.run.assert_not_called()

    literature.run.assert_not_called()


def test_partially_supported_request():

    plan = make_plan(
        [
            make_task(
                "T1",
                "ml",
                "analyze",
            )
        ],
        status="partially_supported",
        limitations=[
            "Model training is unsupported."
        ],
    )

    workflow, _, ml, _ = (
        setup_workflow(plan)
    )

    result = run_research_workflow(
        workflow,
        "Compare and train models.",
    )

    assert result["status"] == "partial"

    assert result["completed_tasks"] == ["T1"]

    assert result["limitations"]

    ml.run.assert_called_once()


def test_execution_history():

    plan = make_plan([
        make_task("T1", "ml", "analyze")
    ])

    workflow, _, _, _ = setup_workflow(
        plan
    )

    result = run_research_workflow(
        workflow,
        "Compare models.",
    )

    events = [
        event["event"]
        for event in result["execution_history"]
    ]

    assert events == [
        "planning_completed",
        "task_selected",
        "task_completed",
        "evidence_consolidated",
    ]


def test_transitive_dependency_failure():

    plan = make_plan([
        make_task("T1", "ml", "analyze"),
        make_task(
            "T2",
            "literature",
            "search",
            depends_on=["T1"],
        ),
        make_task(
            "T3",
            "ml",
            "analyze",
            depends_on=["T2"],
        ),
    ])

    workflow, _, ml, literature = (
        setup_workflow(
            plan,
            ml=make_adapter(status="failed"),
        )
    )

    result = run_research_workflow(
        workflow,
        "Dependent research tasks.",
    )

    assert result["skipped_tasks"] == [
        "T2",
        "T3",
    ]

    ml.run.assert_called_once()

    literature.run.assert_not_called()


def test_planning_failure():

    supervisor = Mock()

    supervisor.create_plan.side_effect = (
        RuntimeError("Planning failed.")
    )

    data = make_adapter()
    ml = make_adapter()
    literature = make_adapter()

    workflow = build_research_workflow(
        supervisor,
        data,
        ml,
        literature,
    )

    result = run_research_workflow(
        workflow,
        "Research question.",
    )

    assert result["status"] == "failed"

    assert result["errors"]

    data.run.assert_not_called()
    ml.run.assert_not_called()
    literature.run.assert_not_called()
