
from precisionmed.agents.data_agent import DataAgent
from precisionmed.schemas.agent_result import AgentTask


agent = DataAgent()

task = AgentTask(
    task_id="data_001",
    agent="data",
    action="cohort_summary",
    question="Describe the TCGA-PRAD cohort.",
)

result = agent.run(task)

print(result.model_dump_json(indent=2))
