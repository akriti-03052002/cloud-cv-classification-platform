
import json
import csv
from pathlib import Path
from datetime import datetime, timezone

class ResultsManager:
    def __init__(self, base_dir="artifacts"):
        self.base_dir = Path(base_dir)
        self.reports_dir = self.base_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def save_report(self, report_data, filename=None):
        """
        Saves evaluation report in JSON format under base_dir/reports/.
        If filename is not provided, generates a unique historical name with timestamp.
        Prevents collision using microseconds if files already exist.
        """
        if not isinstance(report_data, dict):
            raise ValueError("Report data must be a dictionary.")

        report_type = report_data.get("report_type", "evaluation")

        if filename is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"{report_type}_{timestamp}.json"
            target_path = self.reports_dir / filename
        else:
            target_path = self.reports_dir / filename

        if target_path.exists():
            timestamp_micro = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            # If filename was custom, preserve its original stem prefix rather than report_type
            base_stem = Path(filename).stem if filename is not None else report_type
            filename = f"{base_stem}_{timestamp_micro}.json"
            target_path = self.reports_dir / filename

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=4)

        return target_path

    def load_report(self, file_path):
        """
        Loads a single evaluation report JSON.
        Handles missing, corrupted, and invalid files gracefully.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Report file not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Corrupted or invalid JSON format: {str(e)}")

    def export_to_csv(self, report_data, target_csv_path):
        """
        Flattens and exports a single evaluation report into a CSV summary format.
        Preserves existing CSV file if target_csv_path already exists by appending a microsecond suffix.
        """
        target_path = Path(target_csv_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if target_path.exists():
            timestamp_micro = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            stem = target_path.stem
            target_path = target_path.parent / f"{stem}_{timestamp_micro}.csv"

        rows = []
        meta_proj = report_data.get("project", "unknown")
        meta_step = report_data.get("step", "unknown")
        meta_type = report_data.get("report_type", "unknown")
        meta_time = report_data.get("generated_at_utc", "unknown")

        prep_data = report_data.get("preprocessing_latency_ms", {})
        prep_avg = prep_data.get("average", 0.0)

        modules_data = report_data.get("module_stub_latency_ms", {})
        if not modules_data:
            modules_data = report_data.get("module_inference_latency_ms", {})

        for module_name, metrics in modules_data.items():
            rows.append({
                "project": meta_proj,
                "step": meta_step,
                "report_type": meta_type,
                "generated_at_utc": meta_time,
                "preprocessing_avg_ms": prep_avg,
                "module": module_name,
                "module_avg_ms": metrics.get("average", 0.0),
                "module_min_ms": metrics.get("min", 0.0),
                "module_max_ms": metrics.get("max", 0.0),
                "schema_compliant": report_data.get("schema_compliance", {}).get(module_name, False)
            })

        headers = [
            "project", "step", "report_type", "generated_at_utc",
            "preprocessing_avg_ms", "module", "module_avg_ms",
            "module_min_ms", "module_max_ms", "schema_compliant"
        ]

        with open(target_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

        return target_path

    def compare_reports(self, report_a, report_b):
        """
        Compares two historical evaluation report structures.
        Rejects comparisons between development_stub_performance and real inference reports.
        """
        type_a = report_a.get("report_type", "unknown")
        type_b = report_b.get("report_type", "unknown")

        # Reject comparisons between development_stub_performance and real inference
        is_stub_a = "stub" in type_a
        is_stub_b = "stub" in type_b
        if is_stub_a != is_stub_b:
            raise ValueError(
                f"Cannot compare development stub report '{type_a}' with real inference report '{type_b}'."
            )

        comparison = {
            "type_match": type_a == type_b,
            "type_a": type_a,
            "type_b": type_b,
            "preprocessing_diff_ms": None,
            "module_diffs": {}
        }

        avg_a = report_a.get("preprocessing_latency_ms", {}).get("average")
        avg_b = report_b.get("preprocessing_latency_ms", {}).get("average")
        if avg_a is not None and avg_b is not None:
            comparison["preprocessing_diff_ms"] = float(avg_b - avg_a)

        keys_a = "module_stub_latency_ms" if is_stub_a else "module_inference_latency_ms"
        keys_b = "module_stub_latency_ms" if is_stub_b else "module_inference_latency_ms"

        mods_a = report_a.get(keys_a, {})
        mods_b = report_b.get(keys_b, {})

        for mod in set(mods_a.keys()).union(mods_b.keys()):
            m_avg_a = mods_a.get(mod, {}).get("average")
            m_avg_b = mods_b.get(mod, {}).get("average")

            comparison["module_diffs"][mod] = {
                "avg_a": m_avg_a,
                "avg_b": m_avg_b,
                "diff_ms": float(m_avg_b - m_avg_a) if m_avg_a is not None and m_avg_b is not None else None
            }

        return comparison
