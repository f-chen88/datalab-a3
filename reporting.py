import json
import platform
from pathlib import Path

import torch

from visualize import comparison_frame, history_frame


def make_report(root, experiments, mode, split_info=None):
    root = Path(root)
    results = root / "results"
    metrics_dir = results / "metrics"
    table = comparison_frame(metrics_dir, experiments)
    report = {
        "project": "DataLab A3 / dual-norm MSD selection ablation",
        "run_mode": mode,
        "quick_not_for_conclusions": mode != "full",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "split": split_info,
        "threat_models": {"linf_epsilon": 0.03, "l2_epsilon": 0.5},
        "experiments": {},
        "comparison_table": json.loads(table.to_json(orient="records")),
    }
    for name in experiments:
        config_path = results / name / "config.json"
        metric_path = metrics_dir / f"{name}.json"
        df = history_frame(results, name)
        trace = []
        if not df.empty and "selection_diagnostic" in df:
            trace = [row for row in df["selection_diagnostic"].tolist() if isinstance(row, dict)]
        report["experiments"][name] = {
            "config": json.loads(config_path.read_text()) if config_path.exists() else None,
            "evaluation": json.loads(metric_path.read_text()) if metric_path.exists() else None,
            "completed_epochs": int(df["epoch"].max()) if not df.empty else 0,
            "training_seconds": float(df["seconds"].sum()) if not df.empty else None,
            "latest_selection_diagnostic": trace[-1] if trace else None,
        }
    return report


def print_report(report):
    print("======== BEGIN A3 MSD EXPERIMENT REPORT ========")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print("======== END A3 MSD EXPERIMENT REPORT ========")