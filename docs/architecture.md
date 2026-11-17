
# PrecisionMed AI Architecture

## Orchestration
LangGraph supervisor with shared workflow state.

## Specialist agents
1. Biomedical Data Agent
2. Molecular ML Agent
3. Scientific Literature Agent

## Validation
- Local evaluator per specialist
- Global Scientific Validation Agent

## Shared state
- research_question
- task_plan
- data_results
- ml_results
- literature_results
- evaluation_feedback
- retry_counts
- errors
- report

## Recovery policy
- Maximum 2 specialist retries per task
- Maximum 2 global replanning cycles
- No identical repeated failed tool calls
- Preserve inconclusive and negative results
- Stop when no reasonable correction remains

## Tool boundaries
Agents call approved typed Python tools.
No unrestricted code execution.
No optimization against the held-out test set.

## Output
Scientific report with verifiable PMID/DOI
citations, model metrics, uncertainty and
limitations.
