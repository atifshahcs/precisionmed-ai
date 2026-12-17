import json

from precisionmed.workflows.research_workflow import (
    extract_dependency_genes,
)

with open("artifacts/research/results/test_04.json") as f:
    result = json.load(f)

context = result["dependency_context"]["T2"]

genes = extract_dependency_genes(context)

print("Extracted genes:", genes)

assert genes == ["CDH24", "CHRM1"]