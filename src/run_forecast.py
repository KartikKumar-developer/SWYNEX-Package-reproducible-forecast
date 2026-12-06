import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "model_config.json"
OUTPUT_DIR = ROOT / "outputs"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file for reproducibility verification."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    """Load and validate the saved model configuration."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    params = cfg.get("parameters", {})
    if params.get("holdout_days", 0) < 1 or params.get("ma_window", 0) < 1:
        raise ValueError("Constraint violation: holdout_days and ma_window must be >= 1.")
    if params.get("causal_shift", 0) < 1:
        raise ValueError("Constraint violation: causal_shift must be >= 1 to prevent future leakage.")
    return cfg


def load_and_prepare(input_path: str | Path, required_columns: list[str]) -> pd.DataFrame:
    """Validate schema/constraints, forbid silent imputation, and sort by (sku, date)."""
    df = pd.read_csv(input_path, dtype={"sku": str})

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Input dataset is empty (0 rows).")

    null_counts = df[required_columns].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Missing values detected (no silent imputation allowed): {cols_with_nulls}")

    parsed_dates = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isnull().any():
        raise ValueError("Invalid ISO date format detected.")
    df["date"] = parsed_dates

    if (df["units"] < 0).any():
        raise ValueError("Constraint violation: 'units' contains negative values.")
    if not df["promotion"].isin([0, 1]).all():
        raise ValueError("Constraint violation: 'promotion' must only contain 0 or 1.")
    if df.duplicated(subset=["sku", "date"]).any():
        raise ValueError("Constraint violation: duplicate (sku, date) records found.")

    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def run_forecast_from_config(
    config_path: str | Path = DEFAULT_CONFIG,
    input_override: str | Path | None = None,
    output_dir: str | Path = OUTPUT_DIR,
) -> dict:
    """Rerun the configured forecast from fixed inputs and export outputs + SHA-256 manifest."""
    cfg = load_config(config_path)
    params = cfg["parameters"]
    data_cfg = cfg["data"]

    input_path = Path(input_override) if input_override else (ROOT / data_cfg["input_path"])
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(input_path, data_cfg["required_columns"])

    holdout_days = int(params["holdout_days"])
    ma_window = int(params["ma_window"])
    min_periods = int(params["min_periods"])
    shift_steps = int(params["causal_shift"])

    holdout_frames = []
    for sku, grp in df.groupby("sku", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) <= holdout_days:
            raise ValueError(
                f"Constraint violation: SKU {sku} has {len(grp)} rows, "
                f"not enough for a {holdout_days}-day holdout."
            )

        grp["forecast_units"] = (
            grp["units"].shift(shift_steps).rolling(window=ma_window, min_periods=min_periods).mean().round(4)
        )
        holdout_frames.append(grp.iloc[-holdout_days:].copy())

    pred_df = pd.concat(holdout_frames, ignore_index=True)
    pred_df["error"] = (pred_df["units"] - pred_df["forecast_units"]).round(4)

    err = pred_df["units"] - pred_df["forecast_units"]
    metrics_df = pd.DataFrame([{
        "model": cfg["model_name"],
        "holdout_rows": len(pred_df),
        "MAE": round(float(np.abs(err).mean()), 3),
        "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
        "MAPE_%": round(float((np.abs(err) / pred_df["units"].replace(0, np.nan)).mean() * 100), 2),
    }])

    pred_path = out_dir / "forecast_predictions.csv"
    metrics_path = out_dir / "forecast_metrics.csv"
    pred_df.to_csv(pred_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    manifest = {
        "model_name": cfg["model_name"],
        "config_sha256": sha256_file(Path(config_path)),
        "input_sha256": sha256_file(input_path),
        "predictions_sha256": sha256_file(pred_path),
        "metrics_sha256": sha256_file(metrics_path),
        "holdout_rows": len(pred_df),
        "metrics": metrics_df.iloc[0].to_dict(),
    }

    manifest_path = out_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    manifest = run_forecast_from_config()
    print("=== SWYNEX Task 04: Reproducible Forecast Run ===")
    print(f"Model:            {manifest['model_name']}")
    print(f"Holdout Rows:     {manifest['holdout_rows']}")
    print(f"Metrics:          MAE={manifest['metrics']['MAE']}, RMSE={manifest['metrics']['RMSE']}, MAPE={manifest['metrics']['MAPE_%']}%")
    print(f"Input SHA-256:    {manifest['input_sha256'][:16]}...")
    print(f"Output SHA-256:   {manifest['predictions_sha256'][:16]}...")
    print(f"\nSaved forecast_predictions.csv, forecast_metrics.csv, and run_manifest.json to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()