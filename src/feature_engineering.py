from pathlib import Path
import pandas as pd


def build_features(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Convert raw machine sensor readings into a machine-level feature table.

    This mimics the Fabric lakehouse pattern:
    raw/bronze data -> cleaned/silver data -> model-ready/gold features.
    """

    df = pd.read_csv(input_path, parse_dates=["timestamp"])

    # Basic cleaning
    df = df.drop_duplicates()
    df = df.sort_values(["machine_id", "timestamp"])

    numeric_cols = [
        "temperature_c",
        "vibration_mm_s",
        "pressure_psi",
        "rpm",
        "power_kw",
        "oil_quality_pct",
        "error_count",
        "runtime_hours",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_cols] = df.groupby("machine_id")[numeric_cols].ffill().bfill()

    # Rolling window features.
    # 15-minute readings × 16 = 4 hours.
    grouped = df.groupby("machine_id", group_keys=False)

    df["temp_rolling_4h"] = (
        grouped["temperature_c"].rolling(16).mean().reset_index(level=0, drop=True)
    )
    df["vibration_rolling_4h"] = (
        grouped["vibration_mm_s"].rolling(16).mean().reset_index(level=0, drop=True)
    )
    df["pressure_rolling_4h"] = (
        grouped["pressure_psi"].rolling(16).mean().reset_index(level=0, drop=True)
    )
    df["power_rolling_4h"] = (
        grouped["power_kw"].rolling(16).mean().reset_index(level=0, drop=True)
    )
    df["errors_rolling_4h"] = (
        grouped["error_count"].rolling(16).sum().reset_index(level=0, drop=True)
    )

    # Change over the previous 4 hours
    df["temp_change_4h"] = grouped["temperature_c"].diff(16)
    df["vibration_change_4h"] = grouped["vibration_mm_s"].diff(16)
    df["pressure_change_4h"] = grouped["pressure_psi"].diff(16)

    # Drop rows that do not yet have enough history for rolling features
    df = df.dropna()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)
    df.to_parquet(str(output).replace(".csv", ".parquet"), index=False)

    return df


if __name__ == "__main__":
    features = build_features(
        input_path="data/raw/machine_sensor_readings.csv",
        output_path="data/gold/machine_features.csv",
    )

    print(f"Created feature table with {len(features):,} rows")
    print("Saved CSV to: data/gold/machine_features.csv")
    print("Saved Parquet to: data/gold/machine_features.parquet")
    print()
    print(features.head())