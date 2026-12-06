from pathlib import Path
import tempfile
import pandas as pd
from run_forecast import DEFAULT_CONFIG, run_forecast_from_config

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "validation"


def main():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log("=== SWYNEX Task 04: Reproducible Forecast Validation Suite ===\n")

    # T01: Normal input
    try:
        m = run_forecast_from_config(DEFAULT_CONFIG)
        passed = (m["holdout_rows"] == 21) and (m["metrics"]["MAE"] > 0)
        obs = (
            f"21 holdout rows forecast from saved config; "
            f"MAE={m['metrics']['MAE']}, RMSE={m['metrics']['RMSE']}"
        )
        results.append({
            "test_id": "T01",
            "test_case": "Normal input",
            "expected": "Load model_config.json and generate 21 holdout predictions with finite metrics",
            "observed": obs,
            "pass_fail": "PASS" if passed else "FAIL",
            "evidence": "outputs/forecast_predictions.csv & outputs/run_manifest.json",
        })
        log(f"[T01 - Normal input] {'PASS' if passed else 'FAIL'} | {obs}")
    except Exception as e:
        log(f"[T01 - Normal input] FAIL | {e}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # T02: Empty input
        empty_file = tmp / "synthetic_empty.csv"
        empty_file.write_text("date,sku,units,promotion\n", encoding="utf-8")
        try:
            run_forecast_from_config(DEFAULT_CONFIG, input_override=empty_file, output_dir=tmp / "out_empty")
            obs, passed = "No error raised on empty input", False
        except ValueError as e:
            obs, passed = f"ValueError raised: {e}", "empty" in str(e).lower()
        results.append({
            "test_id": "T02",
            "test_case": "Missing or empty input",
            "expected": "Raise ValueError for empty input without silent imputation",
            "observed": obs,
            "pass_fail": "PASS" if passed else "FAIL",
            "evidence": "validation/test_logs.txt (synthetic empty CSV)",
        })
        log(f"[T02 - Missing or empty input] {'PASS' if passed else 'FAIL'} | {obs}")

        # T03: Constraint violation (negative units)
        bad_units = tmp / "synthetic_negative_units.csv"
        bad_units.write_text(
            "date,sku,units,promotion\n2026-01-01,SKU-01,-12,0\n2026-01-02,SKU-01,20,1\n",
            encoding="utf-8",
        )
        try:
            run_forecast_from_config(DEFAULT_CONFIG, input_override=bad_units, output_dir=tmp / "out_bad")
            obs, passed = "No error raised on negative units", False
        except ValueError as e:
            obs, passed = f"ValueError raised: {e}", "negative" in str(e).lower()
        results.append({
            "test_id": "T03",
            "test_case": "Constraint violation",
            "expected": "Raise ValueError when units < 0",
            "observed": obs,
            "pass_fail": "PASS" if passed else "FAIL",
            "evidence": "validation/test_logs.txt (synthetic negative units CSV)",
        })
        log(f"[T03 - Constraint violation] {'PASS' if passed else 'FAIL'} | {obs}")

        # T04: Deterministic reproducibility check (two independent reruns)
        run_a = run_forecast_from_config(DEFAULT_CONFIG, output_dir=tmp / "rerun_a")
        run_b = run_forecast_from_config(DEFAULT_CONFIG, output_dir=tmp / "rerun_b")
        passed = (
            run_a["predictions_sha256"] == run_b["predictions_sha256"]
            and run_a["metrics_sha256"] == run_b["metrics_sha256"]
        )
        obs = (
            f"Rerun A & B identical SHA-256: "
            f"predictions={run_a['predictions_sha256'][:12]}..., "
            f"metrics={run_a['metrics_sha256'][:12]}..."
        )
        results.append({
            "test_id": "T04",
            "test_case": "Deterministic rerun reproducibility",
            "expected": "Two independent reruns from fixed config & input produce identical SHA-256 hashes",
            "observed": obs,
            "pass_fail": "PASS" if passed else "FAIL",
            "evidence": "validation/test_logs.txt & outputs/run_manifest.json",
        })
        log(f"[T04 - Deterministic rerun reproducibility] {'PASS' if passed else 'FAIL'} | {obs}")

    pd.DataFrame(results).to_csv(VAL_DIR / "validation-template.csv", index=False)
    (VAL_DIR / "test_logs.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\nSaved validation/validation-template.csv and validation/test_logs.txt")


if __name__ == "__main__":
    main()