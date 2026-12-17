
import logging

from precisionmed.agents.data_agent import DataAgent
from precisionmed.agents.ml_agent import MLAgent

from precisionmed.schemas.agent_result import AgentTask


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    data_agent = DataAgent()
    ml_agent = MLAgent()

    tasks = [
        AgentTask(
            task_id="data_001",
            agent="data",
            action="cohort_summary",
        ),
        AgentTask(
            task_id="data_002",
            agent="data",
            action="clinical_summary",
        ),
        AgentTask(
            task_id="data_003",
            agent="data",
            action="data_quality",
        ),
        AgentTask(
            task_id="ml_001",
            agent="ml",
            action="compare_models",
        ),
        AgentTask(
            task_id="ml_002",
            agent="ml",
            action="top_genes",
            parameters={
                "model_name": "xgboost",
                "top_k": 5,
            },
        ),
        AgentTask(
            task_id="ml_003",
            agent="ml",
            action="common_genes",
            parameters={"top_k": 20},
        ),
    ]

    agents = {
        "data": data_agent,
        "ml": ml_agent,
    }

    results = []

    for task in tasks:

        agent = agents[task.agent]
        result = agent.run(task)

        results.append(result)

        print("\n" + "=" * 70)
        print(f"TASK: {task.task_id}")
        print(f"ACTION: {task.action}")
        print(f"STATUS: {result.status}")
        print("=" * 70)

        print(result.model_dump_json(indent=2))

    # Cross-agent tool execution:
    # Retrieve annotations and expression for
    # a gene identified by the ML Agent.

    top_gene_result = next(
        result
        for result in results
        if result.task_id == "ml_002"
    )

    if top_gene_result.status == "success":

        genes = top_gene_result.results["genes"]

        if genes:

            gene_id = genes[0]["gene_id"]

            for action in [
                "gene_annotation",
                "gene_expression",
            ]:

                task = AgentTask(
                    task_id=f"data_{action}",
                    agent="data",
                    action=action,
                    parameters={"gene_id": gene_id},
                )

                result = data_agent.run(task)

                results.append(result)

                print("\n" + "=" * 70)
                print(result.model_dump_json(indent=2))

    print("\n" + "=" * 70)
    print("EXECUTION SUMMARY")
    print("=" * 70)

    for result in results:

        print(
            f"{result.task_id:25} "
            f"{result.status:18} "
            f"{result.execution_time_seconds:.4f}s"
        )

    if any(r.status != "success" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
