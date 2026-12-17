"""Conservative deterministic checks; not a general semantic fact checker."""

import re
from precisionmed.schemas.ml_evaluation import EvaluationIssue, MLEvaluationResult

SOURCES = {
    "cross_validation_results": ["cross_validation_results.csv"],
    "common_important_genes": [
        "logistic_gene_importance.csv",
        "xgb_gene_importance.csv",
    ],
    "gene_details": ["combined_gene_importance.csv"],
    "pca_summary": ["pca_explained_variance.csv"],
    "pca_contributing_genes": ["pca_top_genes.csv"],
    "pca_grade_association": ["pca_grade_association.csv"],
    "clustering_summary": ["clustering_evaluation.csv", "clustering_stability.csv"],
    "cluster_grade_association": [
        "cluster_grade_counts.csv",
        "cluster_grade_distribution.csv",
        "cluster_grade_association.csv",
    ],
    "clustering_method_comparison": [
        "clustering_method_comparison.csv",
        "clustering_method_agreement.csv",
    ],
    "cluster_distinguishing_genes": ["cluster_distinguishing_genes.csv"],
}


def required_tools(question):
    q = question.lower()
    required = set()
    if re.search(r"cross[- ]validation", q):
        required.add("cross_validation_results")
    if re.search(r"common genes|overlap|jaccard|common important genes", q):
        required.add("common_important_genes")
    if "annotation" in q or "gene details" in q:
        required.add("gene_details")
    if "pca" in q or "principal component" in q:
        required.add("pca_summary")
        if "gene" in q:
            required.add("pca_contributing_genes")
        if "grade" in q and "association" in q:
            required.add("pca_grade_association")
    if "cluster" in q or "k-means" in q:
        if "configuration" in q or "stability" in q:
            required.add("clustering_summary")
        if "grade" in q and ("association" in q or "distribution" in q):
            required.add("cluster_grade_association")
        if "hierarchical" in q and ("compare" in q or "agreement" in q):
            required.add("clustering_method_comparison")
        if "distinguish" in q and "gene" in q:
            required.add("cluster_distinguishing_genes")
    if (
        "logistic regression" in q
        and "xgboost" in q
        and "compare" in q
        and not re.search(r"cross[- ]validation", q)
    ):
        required.add("model_comparison")
    return required


def contains(text, token):
    return bool(
        re.search(r"(?<![\w.])" + re.escape(str(token)) + r"(?![\w.])", text, re.I)
    )


class MLResponseEvaluator:
    def __init__(self, max_retries=2):
        self.max_retries = max_retries

    def evaluate(
        self, question, response, tool_results, tool_evaluations=None, retry_count=0
    ):
        issues = []
        checks = []
        q = question.lower()
        r = response.lower()

        def error(code, message, action):
            issues.append(
                EvaluationIssue(
                    code=code,
                    severity="error",
                    message=message,
                    corrective_action=action,
                    retryable=True,
                )
            )

        def warning(code, message):
            issues.append(
                EvaluationIssue(code=code, severity="warning", message=message)
            )

        evidence = [
            t for t in tool_results if t.get("execution_status", "success") == "success"
        ]
        names = {t["tool_name"] for t in evidence}
        missing = required_tools(question) - names
        if missing:
            error(
                "REQUIRED_TOOL_NOT_CALLED",
                ", ".join(sorted(missing)),
                "Call the missing tools before answering.",
            )
        else:
            checks.append("recognized_required_tools_present")
        if not response.strip():
            error(
                "EMPTY_RESPONSE", "No answer", "Generate an evidence-grounded answer."
            )
        # Explicit symbol after "of" or "for" in the supported gene-details intent.
        symbols = re.findall(
            r"\b(?:of|for)\s+([A-Z][A-Z0-9-]{1,}(?:\.[0-9]+)?)\b", question
        )
        symbols = [
            s for s in symbols if s not in {"TCGA", "PCA", "SHAP", "ML", "TCGA-PRAD"}
        ]
        if "gene_details" in names and symbols:
            for symbol in symbols:
                if not any(
                    t["tool_name"] == "gene_details"
                    and str(t.get("arguments", {}).get("gene", "")).upper()
                    == symbol.upper()
                    for t in evidence
                ):
                    error(
                        "INCORRECT_GENE_QUERY",
                        f"Original query {symbol} was not used",
                        f'Call gene_details(gene="{symbol}") directly.',
                    )
        sources = set()
        ids = set()
        gene_rows = []

        def walk(x):
            if isinstance(x, dict):
                if isinstance(x.get("source"), str):
                    sources.add(x["source"].replace("\\", "/").split("/")[-1])
                if isinstance(x.get("gene_id"), str):
                    ids.add(x["gene_id"])
                    gene_rows.append(x)
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        for t in evidence:
            name = t["tool_name"]
            data = t.get("result")
            walk(data)
            if (
                name == "pca_grade_association"
                and isinstance(data, dict)
                and data.get("available") is False
            ):
                if not re.search(
                    r"unavailable|not available|not (?:been )?saved|missing", r
                ):
                    error(
                        "MISSING_AVAILABILITY",
                        "PCA association unavailable",
                        "Explicitly report unavailable results.",
                    )
            else:
                sources.update(SOURCES.get(name, []))
            if (
                name == "gene_details"
                and isinstance(data, dict)
                and data.get("found") is False
            ):
                if re.search(
                    r"absent from|not present in|not in the (?:tcga|dataset)", r
                ):
                    error(
                        "UNSUPPORTED_ABSENCE",
                        "Lookup failure does not establish dataset absence",
                        "Report only that the saved importance lookup returned no match.",
                    )
            if (
                name == "clustering_method_comparison"
                and "agreement" in q
                and not re.search(
                    r"agreement|adjusted rand|\bari\b|\bnmi\b|mutual information", r
                )
            ):
                error(
                    "MISSING_REQUESTED_FINDING",
                    "Clustering agreement omitted",
                    "Report agreement statistics from the agreement records.",
                )
            if (
                name == "cluster_grade_association"
                and "count" in q
                and not re.search(r"observed counts?|grade counts?|\|[^\n]*count", r)
            ):
                error(
                    "MISSING_REQUESTED_FINDING",
                    "Observed grade counts not explicitly reported",
                    "Include a labeled observed grade-count table, not just expected counts.",
                )
            if name == "pca_contributing_genes" and re.search(r"\b10\b", q):
                warning(
                    "PCA_COMPONENT_COVERAGE_UNVERIFIED",
                    "Row limit is not per-component coverage; inspect component records.",
                )
        for identifier in re.findall(r"\bENSG\d+(?:\.\d+)?\b", response, re.I):
            if not any(identifier.upper() == i.upper() for i in ids):
                error(
                    "UNSUPPORTED_GENE_ID",
                    identifier,
                    "Use exact identifiers from tool results only.",
                )
        for row in gene_rows:
            symbol = row.get("gene_name")
            identifier = row.get("gene_id")
            if (
                isinstance(symbol, str)
                and contains(response, symbol)
                and not contains(response, identifier)
            ):
                error(
                    "MISSING_GENE_ID",
                    f"{symbol}: {identifier}",
                    "Include the retrieved identifier alongside the gene symbol.",
                )
        if re.search(r"(?:retrieved|obtained|from)\s+(?:the\s+)?ensembl\s+database", r):
            error(
                "UNSUPPORTED_EXTERNAL_RETRIEVAL",
                "No Ensembl retrieval tool is available",
                "Do not claim external database retrieval.",
            )
        if re.search(
            r"chi[- ]square[^.\n]{0,150}(?:assumes?|requires?)[^.\n]{0,80}normal", r
        ):
            error(
                "INCORRECT_STATISTICAL_INTERPRETATION",
                "Chi-square independence does not require normality",
                "Describe independent categorical counts and expected frequencies.",
            )
        # Only check explicit paired numeric comparisons in a single sentence.
        num = r"([+-]?\d+(?:\.\d+)?)\s*%?"
        pattern = (
            r"\b(higher|lower|greater|smaller)\b[^.\n]*?\("
            + num
            + r"\)\s*(?:compared (?:to|with)|than|versus)\s*[^.\n]*?\("
            + num
            + r"\)"
        )
        for m in re.finditer(pattern, r):
            direction, a, b = m.groups()
            a, b = float(a), float(b)
            if (direction in {"higher", "greater"} and a < b) or (
                direction in {"lower", "smaller"} and a > b
            ):
                error(
                    "INCORRECT_METRIC_COMPARISON",
                    m.group(0),
                    "Correct the direction of the numerical comparison.",
                )
        absent = [s for s in sorted(sources) if s.lower() not in r]
        if absent:
            error(
                "MISSING_SOURCE_ARTIFACT",
                ", ".join(absent),
                "List these saved artifact filenames in the answer.",
            )
        if not re.search(
            r"limitation|exploratory|independent validation|not causality|not establish",
            r,
        ):
            warning(
                "MISSING_SCIENTIFIC_LIMITATION",
                "No explicit scientific limitation detected.",
            )
        warning(
            "SEMANTIC_GROUNDING_UNVERIFIED",
            "Rule-based checks do not establish full numerical or semantic grounding.",
        )
        errors = [i for i in issues if i.severity == "error"]
        return MLEvaluationResult(
            tool_name="ml_response",
            status=(
                ("retry" if retry_count < self.max_retries else "failed")
                if errors
                else "accepted"
            ),
            issues=issues,
            checks_passed=checks,
            retry_count=retry_count,
        )
