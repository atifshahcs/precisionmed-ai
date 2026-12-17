
from precisionmed.tools.data_tools import (
    get_cohort_summary,
    get_clinical_summary,
    get_data_quality_report,
)


def test_cohort_summary():

    result = get_cohort_summary()

    assert result["dataset"] == "TCGA-PRAD"
    assert result["target"] == "high_grade"
    assert result["total_patients"] > 0
    assert result["total_samples"] > 0

    labels = {
        row["high_grade"]
        for row in result["class_distribution"]
    }

    assert labels == {0, 1}


def test_clinical_summary():

    result = get_clinical_summary()
    summary = result["summary"]

    assert summary["total_records"] > 0

    assert (
        summary["total_records"]
        == summary["unique_patients"]
        == summary["unique_samples"]
    )

    assert summary["missing_case_ids"] == 0
    assert summary["missing_file_ids"] == 0
    assert summary["missing_high_grade"] == 0
    assert summary["invalid_labels"] == 0


def test_data_quality_report():

    result = get_data_quality_report()

    assert result["status"] == "success"

    assert (
        result["expression_validation"]["passed"]
        is True
    )

    assert (
        result["database_validation"]["passed"]
        is True
    )
