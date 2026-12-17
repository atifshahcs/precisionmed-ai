import json
import logging
import time

from pathlib import Path

from langchain_ollama import ChatOllama

from precisionmed.agents.data_agent import (
    DataAgent,
)

from precisionmed.agents.ml_agent import (
    build_ml_agent,
)

from precisionmed.agents.supervisor import (
    SupervisorAgent,
)

from precisionmed.workflows.ml_workflow import (
    build_ml_workflow,
)

from precisionmed.workflows.specialist_adapters import (
    DataAdapter,
    MLAdapter,
    LiteratureAdapter,
)

from precisionmed.workflows.research_workflow import (
    build_research_workflow,
    run_research_workflow,
)

logging.basicConfig(level=logging.INFO)

### Initialize the LLM and agents

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    num_ctx=8192,
    num_predict=2048,
    keep_alive="30m",
    base_url="http://localhost:11434",
)



# Supervisor
supervisor = SupervisorAgent(llm)

# Data Agent
data_agent = DataAgent()

# ML Agent and its internal LangGraph
ml_agent = build_ml_agent(llm)

ml_workflow = build_ml_workflow(
    ml_agent
)

# Initialize literature retrieval and agent
from precisionmed.retrieval.semantic_search import ScientificRetriever
from precisionmed.retrieval.literature_client import LiteratureClient
from precisionmed.retrieval.literature_adapter import DynamicLiteratureRetrievalAdapter
from precisionmed.agents.literature_agent import LiteratureAgent
from precisionmed.evaluators.literature_evaluator import LiteratureEvaluator

literature_client = LiteratureClient()
scientific_retriever = ScientificRetriever(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
dynamic_retriever = DynamicLiteratureRetrievalAdapter(
    client=literature_client,
    retriever=scientific_retriever,
    top_k=15,
    initial_limit=100,
    retry_limit=50,
)
literature_evaluator = LiteratureEvaluator(
    min_publications=3,
    min_relevance=0.50,)

literature_agent = LiteratureAgent(
    retriever=dynamic_retriever,
    evaluator=literature_evaluator,
    max_retries=2,
)

# Initialize specialist adapters
data_adapter = DataAdapter(agent=data_agent)
ml_adapter = MLAdapter(workflow=ml_workflow)
literature_adapter = LiteratureAdapter(agent=literature_agent)


workflow = build_research_workflow(
    supervisor=supervisor,
    data_adapter=data_adapter,
    ml_adapter=ml_adapter,
    literature_adapter=literature_adapter,
)


test_questions = [
    {
        "id": 1,
        "name": "Data Agent",
        "question": (
            "Summarize the TCGA-PRAD clinical cohort."
        ),
    },
    {
        "id": 2,
        "name": "ML Agent",
        "question": (
            "Compare Logistic Regression and "
            "XGBoost performance."
        ),
    },
    {
        "id": 3,
        "name": "Literature Agent",
        "question": (
            "Find literature about CD38 "
            "in prostate cancer."
        ),
    },
    {
        "id": 4,
        "name": "ML to Literature",
        "question": (
            "Identify common important genes "
            "selected by Logistic Regression "
            "and XGBoost and investigate their "
            "biological relevance in prostate "
            "cancer."
        ),
    },
    {
        "id": 5,
        "name": "Integrated Research",
        "question": (
            "Summarize the TCGA-PRAD cohort, "
            "compare Logistic Regression and "
            "XGBoost performance, identify "
            "common important genes, and "
            "investigate their biological "
            "relevance using scientific literature."
        ),
    },
    {
        "id": 6,
        "name": "Unsupported Request",
        "question": (
            "Train a new deep learning model "
            "for prostate cancer prediction."
        ),
    },
    {
        "id": 7,
        "name": "Partially Supported Request",
        "question": (
            "Compare Logistic Regression and "
            "XGBoost performance and train "
            "a new deep learning model."
        ),
    },
]


output_dir = Path(
    "artifacts/research/results"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

# Initially test individual specialists.
#selected_tests = [1, 2, 3]
selected_tests = [4, 5, 6, 7]

for test in test_questions:

    if test["id"] not in selected_tests:
        continue

    print("\n" + "=" * 80)
    print(f"Test {test['id']}: {test['name']}")
    print(f"Question: {test['question']}")
    print("=" * 80)

    start_time = time.perf_counter()

    try:

        result = run_research_workflow(
            workflow,
            test["question"],
        )

        print("\nResearch status:")
        print(result["status"])

        print("\nPlan status:")
        print(result.get("plan_status"))

        print("\nResearch plan:")

        print(json.dumps(
            result.get("plan", []),
            indent=4,
            default=str,
        ))

        print("\nCompleted tasks:")
        print(result.get("completed_tasks", []))

        print("\nFailed tasks:")
        print(result.get("failed_tasks", []))

        print("\nSkipped tasks:")
        print(result.get("skipped_tasks", []))

        print("\nSpecialist results:")

        for task_id, specialist in result.get(
            "specialist_results", {}
        ).items():

            print("\n" + "-" * 60)

            print(f"Task: {task_id}")

            print(
                "Agent:",
                specialist["agent"],
            )

            print(
                "Status:",
                specialist["status"],
            )

            print(
                "Attempts:",
                specialist["attempts"],
            )

            print(
                "Response:",
                specialist.get("response", ""),
            )

            print(
                "Result fields:",
                list(
                    specialist.get(
                        "results", {}
                    ).keys()
                ),
            )

            print(
                "Errors:",
                specialist.get("errors", []),
            )

            print(
                "Limitations:",
                specialist.get("limitations", []),
            )

        print("\nExecution history:")

        for event in result.get(
            "execution_history", []
        ):

            print(
                event["event"],
                event.get("task_id"),
                event["status"],
            )

        print("\nResearch limitations:")
        print(result.get("limitations", []))

        output_file = (
            output_dir
            / f"test_{test['id']:02d}.json"
        )

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                default=str,
                ensure_ascii=False,
            )

        print(
            "\nSaved result:",
            output_file,
        )

    except Exception as exc:

        logging.exception(
            "Research workflow failed."
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

    finally:

        elapsed = (
            time.perf_counter()
            - start_time
        )

        print(
            f"\nExecution time: {elapsed:.2f} seconds"
        )

