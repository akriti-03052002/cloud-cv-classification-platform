
import pytest
import json
import csv
from pathlib import Path
from src.evaluation.results_manager import ResultsManager

@pytest.fixture
def results_manager(tmp_path):
    return ResultsManager(base_dir=tmp_path)

@pytest.fixture
def dummy_report():
    return {
        "project": "cloud-cv-classification-platform",
        "step": "8.15",
        "report_type": "development_stub_performance",
        "generated_at_utc": "2026-12-23T13:00:00Z",
        "preprocessing_latency_ms": {
            "average": 5.0,
            "min": 4.5,
            "max": 5.5
        },
        "module_stub_latency_ms": {
            "clothing": {"average": 6.0, "min": 5.8, "max": 6.2}
        },
        "schema_compliance": {
            "clothing": True
        }
    }

def test_save_and_load_report(results_manager, dummy_report):
    saved_path = results_manager.save_report(dummy_report, filename="test_report.json")
    assert saved_path.name == "test_report.json"
    assert saved_path.exists()

    loaded_data = results_manager.load_report(saved_path)
    assert loaded_data["project"] == "cloud-cv-classification-platform"
    assert loaded_data["preprocessing_latency_ms"]["average"] == 5.0

def test_save_report_generates_unique_historical_name(results_manager, dummy_report):
    path1 = results_manager.save_report(dummy_report)
    path2 = results_manager.save_report(dummy_report)
    assert path1 != path2
    assert path1.exists() and path2.exists()

def test_save_report_collision_prevention(results_manager, dummy_report):
    # Save original
    path1 = results_manager.save_report(dummy_report, filename="custom_report.json")
    assert path1.name == "custom_report.json"

    # Attempt saving again with identical filename
    path2 = results_manager.save_report(dummy_report, filename="custom_report.json")
    assert path2 != path1
    assert "custom_report" in path2.name
    assert path1.exists() and path2.exists()

def test_load_report_corrupted_or_missing(results_manager, tmp_path):
    with pytest.raises(FileNotFoundError):
        results_manager.load_report(tmp_path / "non_existent.json")

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{\"key\": invalid_json}")
    with pytest.raises(ValueError, match="Corrupted or invalid JSON format"):
        results_manager.load_report(corrupt_file)

def test_export_to_csv_collision_prevention(results_manager, dummy_report, tmp_path):
    csv_path = tmp_path / "output_summary.csv"
    # First Export
    path1 = results_manager.export_to_csv(dummy_report, csv_path)
    assert path1 == csv_path

    # Second Export (forces file preservation)
    path2 = results_manager.export_to_csv(dummy_report, csv_path)
    assert path2 != path1
    assert path1.exists() and path2.exists()

def test_compare_reports(results_manager, dummy_report):
    report_a = dummy_report
    report_b = dummy_report.copy()
    report_b["preprocessing_latency_ms"] = {"average": 8.0, "min": 7.5, "max": 8.5}
    report_b["module_stub_latency_ms"] = {
        "clothing": {"average": 10.0, "min": 9.5, "max": 10.5}
    }

    comparison = results_manager.compare_reports(report_a, report_b)
    assert comparison["type_match"] is True
    assert comparison["preprocessing_diff_ms"] == 3.0
    assert comparison["module_diffs"]["clothing"]["diff_ms"] == 4.0

def test_compare_reports_type_mismatch_validation(results_manager, dummy_report):
    report_a = dummy_report
    
    # Create a real inference report signature (lacks 'stub')
    report_b = dummy_report.copy()
    report_b["report_type"] = "production_real_inference"
    report_b["module_inference_latency_ms"] = {
        "clothing": {"average": 12.0, "min": 11.0, "max": 13.0}
    }
    report_b.pop("module_stub_latency_ms", None)

    with pytest.raises(ValueError, match="Cannot compare development stub report"):
        results_manager.compare_reports(report_a, report_b)
