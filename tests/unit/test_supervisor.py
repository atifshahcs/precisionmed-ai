
from unittest.mock import Mock

import pytest

from pydantic import ValidationError


from precisionmed.agents.supervisor import (
    ResearchPlan,
    SupervisorAgent,
    validate_plan,
    select_next_task,
    find_blocked_tasks,
)

from precisionmed.schemas.research_state import (
    ResearchTask,
    initialize_research_state,
)


def make_task(
    task_id="task_001",
    agent="ml",
    action="analyze",
    depends_on=None,
    question="Compare saved model performance.",
):

    return ResearchTask(
        task_id=task_id,
        agent=agent,
        action=action,
        question=question,
        depends_on=depends_on or [],
    )


def make_plan(tasks):

    return ResearchPlan(
        status="supported",
        reasoning="Execute required analyses.",
        limitations=[],
        tasks=tasks,
    )


def test_valid_plan():

    plan = make_plan([
        make_task()
    ])

    validate_plan(plan)


def test_invalid_action():

    plan = make_plan([
        make_task(
            agent="ml",
            action="search",
        )
    ])

    with pytest.raises(
        ValueError,
        match="Unsupported action",
    ):
        validate_plan(plan)


def test_duplicate_task_ids():

    plan = make_plan([
        make_task(),
        make_task(),
    ])

    with pytest.raises(
        ValueError,
        match="Duplicate task IDs",
    ):
        validate_plan(plan)


def test_duplicate_research_tasks():

    plan = make_plan([
        make_task(task_id="task_001"),
        make_task(task_id="task_002"),
    ])

    with pytest.raises(
        ValueError,
        match="Duplicate research task",
    ):
        validate_plan(plan)


def test_unknown_dependency():

    plan = make_plan([
        make_task(
            depends_on=["unknown_task"]
        )
    ])

    with pytest.raises(
        ValueError,
        match="Unknown dependency",
    ):
        validate_plan(plan)


def test_self_dependency():

    plan = make_plan([
        make_task(
            depends_on=["task_001"]
        )
    ])

    with pytest.raises(
        ValueError,
        match="depends on itself",
    ):
        validate_plan(plan)


def test_circular_dependency():

    plan = make_plan([
        make_task(
            task_id="task_001",
            depends_on=["task_002"],
        ),
        make_task(
            task_id="task_002",
            depends_on=["task_001"],
        ),
    ])

    with pytest.raises(
        ValueError,
        match="Circular dependency",
    ):
        validate_plan(plan)


def test_non_pending_initial_status():

    task = make_task()

    task.status = "accepted"

    plan = make_plan([task])

    with pytest.raises(
        ValueError,
        match="pending status",
    ):
        validate_plan(plan)


def test_select_independent_task():

    state = initialize_research_state(
        "Compare models."
    )

    state["plan"] = [
        make_task().model_dump()
    ]

    task = select_next_task(state)

    assert task.task_id == "task_001"


def test_wait_for_dependency():

    state = initialize_research_state(
        "Investigate important genes."
    )

    ml_task = make_task()

    ml_task.status = "running"

    literature_task = make_task(
        task_id="task_002",
        agent="literature",
        action="search",
        depends_on=["task_001"],
        question="Find gene-specific literature.",
    )

    state["plan"] = [
        ml_task.model_dump(),
        literature_task.model_dump(),
    ]

    assert select_next_task(state) is None


def test_select_dependent_task():

    state = initialize_research_state(
        "Investigate important genes."
    )

    ml_task = make_task()

    ml_task.status = "accepted"

    literature_task = make_task(
        task_id="task_002",
        agent="literature",
        action="search",
        depends_on=["task_001"],
        question="Find gene-specific literature.",
    )

    state["plan"] = [
        ml_task.model_dump(),
        literature_task.model_dump(),
    ]

    state["specialist_results"] = {
        "task_001": {
            "status": "accepted"
        }
    }

    task = select_next_task(state)

    assert task.task_id == "task_002"


def test_find_blocked_tasks():

    state = initialize_research_state(
        "Investigate important genes."
    )

    ml_task = make_task()

    ml_task.status = "failed"

    literature_task = make_task(
        task_id="task_002",
        agent="literature",
        action="search",
        depends_on=["task_001"],
    )

    state["plan"] = [
        ml_task.model_dump(),
        literature_task.model_dump(),
    ]

    state["specialist_results"] = {
        "task_001": {
            "status": "failed"
        }
    }

    blocked = find_blocked_tasks(state)

    assert len(blocked) == 1

    assert blocked[0].task_id == "task_002"


def test_independent_task_after_failure():

    state = initialize_research_state(
        "Compare models and retrieve cohort."
    )

    ml_task = make_task()

    ml_task.status = "failed"

    literature_task = make_task(
        task_id="task_002",
        agent="literature",
        action="search",
        depends_on=["task_001"],
    )

    data_task = make_task(
        task_id="task_003",
        agent="data",
        action="cohort_summary",
        question="Retrieve cohort summary.",
    )

    state["plan"] = [
        ml_task.model_dump(),
        literature_task.model_dump(),
        data_task.model_dump(),
    ]

    state["specialist_results"] = {
        "task_001": {
            "status": "failed"
        }
    }

    task = select_next_task(state)

    assert task.task_id == "task_003"


def test_supervisor_creates_plan():

    llm = Mock()

    planner = llm.with_structured_output.return_value

    planner.invoke.return_value = make_plan([
        make_task()
    ])

    supervisor = SupervisorAgent(llm)

    plan = supervisor.create_plan(
        "Compare saved model performance."
    )

    assert len(plan.tasks) == 1

    assert plan.tasks[0].agent == "ml"

    planner.invoke.assert_called_once()


def test_supervisor_corrects_invalid_plan():

    llm = Mock()

    planner = llm.with_structured_output.return_value

    invalid_plan = make_plan([
        make_task(action="search")
    ])

    valid_plan = make_plan([
        make_task()
    ])

    planner.invoke.side_effect = [
        invalid_plan,
        valid_plan,
    ]

    supervisor = SupervisorAgent(llm)

    plan = supervisor.create_plan(
        "Compare saved model performance."
    )

    assert plan.tasks[0].action == "analyze"

    assert planner.invoke.call_count == 2

    second_call = planner.invoke.call_args_list[1]

    messages = second_call.args[0]

    assert "Corrective feedback" in (
        messages[-1].content
    )


def test_supervisor_retry_limit():

    llm = Mock()

    planner = llm.with_structured_output.return_value

    planner.invoke.return_value = make_plan([
        make_task(action="search")
    ])

    supervisor = SupervisorAgent(
        llm,
        max_planning_retries=2,
    )

    with pytest.raises(
        RuntimeError,
        match="could not generate",
    ):

        supervisor.create_plan(
            "Compare models."
        )

    assert planner.invoke.call_count == 3


def test_supervisor_empty_question():

    supervisor = SupervisorAgent(Mock())

    with pytest.raises(ValueError):

        supervisor.create_plan("   ")

def test_unknown_action_rejected_by_schema():

    with pytest.raises(ValidationError):

        make_task(
            action="model_comparison"
        )


def test_unsupported_plan_is_valid():

    plan = ResearchPlan(
        status="unsupported",
        reasoning="Model training is unavailable.",
        limitations=[
            "Model training is unsupported."
        ],
        tasks=[],
    )

    validate_plan(plan)

    assert len(plan.tasks) == 0


def test_unsupported_plan_with_tasks():

    plan = ResearchPlan(
        status="unsupported",
        reasoning="Model training is unavailable.",
        limitations=[
            "Model training is unsupported."
        ],
        tasks=[make_task()],
    )

    with pytest.raises(
        ValueError,
        match="must not contain tasks",
    ):
        validate_plan(plan)


def test_supported_plan_without_tasks():
    

    plan = ResearchPlan(
        status="supported",
        reasoning="Compare models.",
        tasks=[],
        limitations=[],
    )

    with pytest.raises(
        ValueError,
        match="at least one task",
    ):
        validate_plan(plan)


def test_partially_supported_plan():

    plan = ResearchPlan(
        status="partially_supported",
        reasoning="Only model comparison is supported.",
        limitations=[
            "Model training is unavailable."
        ],
        tasks=[make_task()],
    )

    validate_plan(plan)


def test_partial_plan_without_limitations():
   

    plan = ResearchPlan(
        status="partially_supported",
        reasoning="Only some tasks are supported.",
        tasks=[make_task()],
        limitations=[]
    )

    with pytest.raises(
        ValueError,
        match="imitations field must contain",
    ):
        validate_plan(plan)
