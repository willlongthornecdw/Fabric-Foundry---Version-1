from pathlib import Path
import numpy as np
import pandas as pd


def generate_sensor_data(
    n_machines: int = 20,
    days: int = 30,
    freq: str = "15min",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic manufacturing sensor data for a predictive maintenance demo.

    Each row represents a sensor reading from a machine on the manufacturing floor.
    The target variable is failure_within_24h.
    """

    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("15min"),
        periods=int((24 * 60 / 15) * days),
        freq=freq,
    )

    rows = []

    for machine_number in range(1, n_machines + 1):
        machine_id = f"M-{machine_number:03d}"
        line_id = f"L-{((machine_number - 1) // 5) + 1}"

        machine_age_years = rng.integers(1, 12)

        base_temp = rng.normal(68, 4)
        base_vibration = rng.normal(2.2, 0.4)
        base_pressure = rng.normal(100, 8)
        base_rpm = rng.normal(1500, 80)
        base_power = rng.normal(12, 2)

        degradation = rng.uniform(0.0, 0.4)

        for ts in timestamps:
            # Gradual machine wear over time
            degradation += rng.normal(0.002, 0.001)
            degradation = max(0, degradation)

            temperature_c = base_temp + degradation * 8 + rng.normal(0, 2)
            vibration_mm_s = base_vibration + degradation * 1.2 + rng.normal(0, 0.25)
            pressure_psi = base_pressure - degradation * 5 + rng.normal(0, 3)
            rpm = base_rpm + rng.normal(0, 30)
            power_kw = base_power + degradation * 2 + rng.normal(0, 0.8)
            oil_quality_pct = max(0, 100 - degradation * 15 + rng.normal(0, 2))

            error_count = rng.poisson(max(0.05, degradation * 0.8))

            runtime_hours = (
                machine_age_years * 365 * 24
                + ((ts - timestamps[0]).total_seconds() / 3600)
            )

            # Higher risk when temperature/vibration/power/errors rise
            # and pressure/oil quality fall.
            risk_score = (
                0.035 * max(temperature_c - 75, 0)
                + 0.90 * max(vibration_mm_s - 3.0, 0)
                + 0.02 * max(95 - pressure_psi, 0)
                + 0.04 * max(power_kw - 14, 0)
                + 0.03 * max(50 - oil_quality_pct, 0)
                + 0.25 * error_count
            )

            failure_probability = 1 / (1 + np.exp(-(risk_score - 3.0)))
            failure_within_24h = rng.random() < failure_probability

            if failure_within_24h:
                failure_type = rng.choice(
                    [
                        "bearing_wear",
                        "overheating",
                        "hydraulic_pressure",
                        "lubrication",
                    ],
                    p=[0.35, 0.30, 0.20, 0.15],
                )

                maintenance_performed = rng.random() < 0.70

                # If maintenance happens, degradation partially resets.
                if maintenance_performed:
                    degradation *= rng.uniform(0.20, 0.60)
            else:
                failure_type = "none"
                maintenance_performed = False

            rows.append(
                {
                    "timestamp": ts,
                    "machine_id": machine_id,
                    "line_id": line_id,
                    "temperature_c": round(temperature_c, 2),
                    "vibration_mm_s": round(vibration_mm_s, 3),
                    "pressure_psi": round(pressure_psi, 2),
                    "rpm": round(rpm, 0),
                    "power_kw": round(power_kw, 2),
                    "oil_quality_pct": round(oil_quality_pct, 2),
                    "error_count": int(error_count),
                    "runtime_hours": round(runtime_hours, 1),
                    "maintenance_performed": bool(maintenance_performed),
                    "failure_within_24h": int(failure_within_24h),
                    "failure_type": failure_type,
                }
            )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_sensor_data()

    csv_path = output_dir / "machine_sensor_readings.csv"
    parquet_path = output_dir / "machine_sensor_readings.parquet"

    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)

    print(f"Generated {len(df):,} rows")
    print(f"Saved CSV to: {csv_path}")
    print(f"Saved Parquet to: {parquet_path}")
    print()
    print(df.head())
    print()
    print("Failure rate:")
    print(df["failure_within_24h"].value_counts(normalize=True))