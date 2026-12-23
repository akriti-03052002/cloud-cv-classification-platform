
import pytest
from pathlib import Path
from PIL import Image
from src.evaluation.performance_tester import evaluate_pipeline_performance

@pytest.fixture
def sample_test_image(tmp_path):
    image_path = tmp_path / "perf_test_image.png"
    img = Image.new("RGB", (224, 224), color="green")
    img.save(image_path)
    return image_path

def test_performance_tester_nominal(sample_test_image):
    # Execute the performance evaluator with 2 runs per component
    results = evaluate_pipeline_performance(sample_test_image, num_runs=2)
    
    # Assert top level structure keys are present
    assert "preprocessing" in results
    assert "modules" in results
    
    # Assert preprocessing metrics are computed
    prep = results["preprocessing"]
    assert "average_latency_ms" in prep
    assert prep["average_latency_ms"] > 0.0
    
    # Assert all four target classification modules were successfully evaluated
    expected_modules = {"clothing", "colour", "posture", "safety_equipment"}
    assert set(results["modules"].keys()) == expected_modules
    
    # Assert schema validation & baseline latency stats exist for each module
    for module_name, stats in results["modules"].items():
        assert stats["schema_valid"] is True
        assert "average_latency_ms" in stats
        assert "status_returned" in stats
        assert "stub_not_implemented" in stats["status_returned"]

def test_performance_tester_missing_image():
    non_existent_image = "datasets/samples/non_existent_performance_test.png"
    with pytest.raises(FileNotFoundError):
        evaluate_pipeline_performance(non_existent_image)
