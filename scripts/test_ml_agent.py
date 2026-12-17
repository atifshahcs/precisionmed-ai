
from precisionmed.agents.ml_agent import MLAgent
from precisionmed.schemas.agent_result import AgentTask


agent = MLAgent()

task = AgentTask(
    task_id="ml_001",
    agent="ml",
    action="top_genes",
    question=(
        "Which genes are most important for "
        "XGBoost high-grade cancer prediction?"
    ),
    parameters={
        "model_name": "xgboost",
        "top_k": 10,
    },
)

result = agent.run(task)

print(result.model_dump_json(indent=2))
