
import time
from pathlib import Path
import numpy as np
from src.classification.pipeline import run_classification_pipeline
from src.preprocessing.image_preprocessor import preprocess_image
from src.classification.validator import validate_classification_request

def evaluate_pipeline_performance(image_path, num_runs=5):
    """
    Measures the execution latency and validates routing for all four classification modules.
    Separates preprocessing time from pipeline (stub) execution latency.
    """
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Target image for performance testing not found at: {img_path}")

    modules = ["clothing", "colour", "posture", "safety_equipment"]
    results = {}
    
    # 1. Measure Preprocessing Latency
    prep_times = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        _ = preprocess_image(img_path)
        prep_times.append(time.perf_counter() - start_time)
        
    results["preprocessing"] = {
        "average_latency_ms": float(np.mean(prep_times) * 1000),
        "min_latency_ms": float(np.min(prep_times) * 1000),
        "max_latency_ms": float(np.max(prep_times) * 1000)
    }

    # 2. Measure Module Pipeline Latency (Stub inference execution)
    results["modules"] = {}
    for module in modules:
        pipeline_times = []
        outputs = []
        for _ in range(num_runs):
            start_time = time.perf_counter()
            out = run_classification_pipeline(module, img_path)
            pipeline_times.append(time.perf_counter() - start_time)
            outputs.append(out)
            
        # Standardized schema validation checks on final output
        last_output = outputs[-1]
        schema_ok = (
            isinstance(last_output, dict) and
            "module" in last_output and
            "prediction" in last_output and
            "confidence" in last_output and
            "status" in last_output
        )

        results["modules"][module] = {
            "average_latency_ms": float(np.mean(pipeline_times) * 1000),
            "min_latency_ms": float(np.min(pipeline_times) * 1000),
            "max_latency_ms": float(np.max(pipeline_times) * 1000),
            "schema_valid": schema_ok,
            "status_returned": last_output.get("status", "")
        }
        
    return results
