# Fabric + Foundry Predictive Maintenance Lab — Version 1

This project is a synthetic predictive maintenance lab for a manufacturing scenario.

The goal is to simulate the early stages of an enterprise AI workflow:

1. Generate manufacturing floor telemetry
2. Organize the data using a lakehouse-style medallion pattern
3. Create a model-ready gold feature table
4. Train a predictive maintenance model
5. Evaluate whether the model can predict machine failure
6. Learn why the first model did not perform well

This repo represents **Version 1** of the project. The important outcome is not that the model works. The important outcome is that the workflow exposes a realistic enterprise AI problem: having sensor data does not automatically mean you have a predictive dataset.

## Business Scenario

A manufacturing customer wants to get more value from data coming off the factory floor.

The desired business outcome is to predict maintenance needs earlier, reduce unplanned downtime, and maximize uptime across production lines.

In a real Microsoft architecture, this workflow could map to:

* **Microsoft Fabric** for the data platform
* **OneLake** as the unified data foundation
* **Fabric Lakehouse** for bronze, silver, and gold tables
* **Azure AI Foundry / Azure ML concepts** for model development and operationalization
* A future AI assistant or agent layer to explain risk and recommend maintenance actions

This repo implements a local toy version of that pattern using Python and synthetic data.

## Project Narrative

The first version of this lab follows a common enterprise AI path:

> We generated data, cleaned it, enriched it, trained a model, and discovered that the model was not predictive.

That is not a failure of the project. It is the lesson.

The initial model produced:

```text
ROC AUC: 0.476
```

A ROC AUC near 0.50 means the model is roughly no better than random guessing. A score below 0.50 means the model may actually be ranking risky machines worse than random.

This tells us that the first version of the dataset does not encode the business outcome clearly enough for the model to learn from it.

## Why This Matters

A manufacturer may say:

> “We have a lot of sensor data. Let’s use AI to predict maintenance.”

But raw telemetry alone is not enough.

A useful predictive maintenance dataset usually needs:

* reliable machine identifiers
* clean timestamped sensor readings
* known maintenance events
* actual failure events
* downtime records
* production context
* technician notes
* a clear definition of the prediction target

In this first version, the synthetic data includes a column called `failure_within_24h`, but the label is generated in a simplistic way. As a result, the model does not learn a strong predictive relationship between telemetry patterns and future failures.

That creates the central learning:

> Predictive maintenance is not just a modeling problem. It is a data engineering, labeling, and business-definition problem.

## Architecture

Conceptual architecture:

```text
Synthetic manufacturing telemetry
        ↓
Raw data layer
        ↓
Cleaned and enriched feature table
        ↓
Predictive maintenance model
        ↓
Model evaluation
        ↓
Learning: the label/data design needs to be improved
```

In a real Fabric implementation, this would map to:

```text
Manufacturing floor systems
        ↓
Fabric ingestion pipeline
        ↓
OneLake / Fabric Lakehouse
        ↓
Bronze: raw telemetry
        ↓
Silver: cleaned and standardized sensor readings
        ↓
Gold: model-ready predictive features
        ↓
Predictive model
        ↓
Maintenance risk scoring
        ↓
Technician feedback and actual outcomes
```

## Medallion Pattern in This Repo

This repo uses a simplified version of the medallion architecture.

### Raw Layer

Location:

```text
data/raw/machine_sensor_readings.csv
data/raw/machine_sensor_readings.parquet
```

The raw layer represents synthetic manufacturing floor telemetry.

Each row is one machine reading at one timestamp.

Example fields:

```text
timestamp
machine_id
line_id
temperature_c
vibration_mm_s
pressure_psi
rpm
power_kw
oil_quality_pct
error_count
runtime_hours
maintenance_performed
failure_within_24h
failure_type
```

The raw layer is meant to preserve what came off the factory floor.

### Gold Layer

Location:

```text
data/gold/machine_features.csv
data/gold/machine_features.parquet
```

The gold layer is the model-ready feature table.

It includes the original readings plus additional trend-aware features such as:

```text
temp_rolling_4h
vibration_rolling_4h
pressure_rolling_4h
power_rolling_4h
errors_rolling_4h
temp_change_4h
vibration_change_4h
pressure_change_4h
```

These features add context. For example, the model should not only see current vibration. It should also see whether vibration has been rising over the previous four hours.

In a production implementation, this project would likely include a separate silver layer. In this V1 lab, the feature engineering script performs both basic cleanup and gold feature creation.

## Repository Structure

```text
fabric-foundry-predictive-maintenance-lab/
  README.md
  requirements.txt

  data/
    raw/
      machine_sensor_readings.csv
      machine_sensor_readings.parquet
    gold/
      machine_features.csv
      machine_features.parquet

  src/
    generate_data.py
    feature_engineering.py
    train_model.py

  outputs/
    predictive_maintenance_model.joblib
    model_metrics.json
```

## How to Run

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install pandas numpy scikit-learn matplotlib pyarrow joblib notebook ipykernel
```

Optional:

```powershell
pip freeze > requirements.txt
```

### 3. Generate synthetic manufacturing telemetry

```powershell
python src\generate_data.py
```

Expected outputs:

```text
data/raw/machine_sensor_readings.csv
data/raw/machine_sensor_readings.parquet
```

### 4. Create the gold feature table

```powershell
python src\feature_engineering.py
```

Expected outputs:

```text
data/gold/machine_features.csv
data/gold/machine_features.parquet
```

### 5. Train the predictive maintenance model

```powershell
python src\train_model.py
```

Expected outputs:

```text
outputs/predictive_maintenance_model.joblib
outputs/model_metrics.json
```

## Initial Model Results

The first model produced the following results:

```text
ROC AUC: 0.476

Confusion matrix:
[[11871, 1717], [636, 96]]
```

Interpreting the confusion matrix:

```text
True negatives:  11,871
False positives:  1,717
False negatives:    636
True positives:      96
```

The model correctly identified only 96 out of 732 actual failure cases in the test set.

That means the first model missed most of the actual failure events.

## Interpretation

The pipeline worked technically:

```text
raw telemetry → gold features → trained model → evaluation metrics
```

But the model did not perform well.

This suggests that the issue is not the Python workflow itself. The issue is the quality of the training signal.

The likely problems are:

1. The synthetic failure label is too noisy.
2. The label does not truly represent a future-looking failure event.
3. The model is being asked to predict a business outcome that was not cleanly encoded in the data.
4. The dataset needs a better relationship between machine degradation, actual failure events, maintenance events, and future failure labels.

## Key Lesson

This is the main takeaway from V1:

> Having data does not mean you have a predictive data product.

The first model did not fail because AI is bad. It failed because the first version of the data product did not yet encode the business outcome we wanted to predict.

In a real manufacturing engagement, this would trigger a return to discovery and data engineering:

* How are actual machine failures logged?
* Are maintenance events preventive or reactive?
* Are downtime events tied to specific machines?
* Are technician notes available?
* Do sensor readings map correctly to equipment IDs?
* Are timestamps consistent across systems?
* What exactly are we predicting: failure, downtime, maintenance need, or quality risk?

## What This Repo Demonstrates

This repo demonstrates the first half of an applied AI learning loop:

```text
1. Build the data pipeline
2. Create a model-ready dataset
3. Train a model
4. Evaluate the model
5. Discover the data/labeling problem
```

The next step is to create a second version of the project that re-engineers the synthetic data and target label.

## Planned V2

The next repo will improve the data generation and labeling process.

Instead of generating `failure_within_24h` directly at each row, V2 should:

1. Simulate machine health and degradation over time
2. Generate actual failure events
3. Create a true future-looking label:

```text
Will this machine fail within the next 24 hours?
```

4. Rebuild the gold feature table
5. Retrain the model
6. Compare V1 and V2 model performance

Expected learning:

> Better labels and better data engineering should produce a more predictive model.

## Strategic Learning Goal

This project is part of a broader learning path around applied AI in the enterprise.

The ultimate goal is to understand how a company could build a learning loop where:

```text
manufacturing data
+ lakehouse architecture
+ predictive analytics
+ human technician feedback
+ private evals
= continuously improving AI capability
```

That is the enterprise AI pattern: not just using a model, but building an organizational learning system around the model.

## Disclaimer

This project uses synthetic data and a toy model. It is not production-ready and should not be used for real maintenance decisions.

The purpose is educational: to understand the workflow, architecture, and common failure modes of predictive maintenance projects.
