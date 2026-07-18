# NetDefender: CICIDS2017 Network Intrusion Detection

NetDefender is a Python research project for building and evaluating a Network Intrusion Detection System (NIDS) on the CICIDS2017 dataset. It provides a fully scripted pipeline from raw data ingestion to model training and a simple real‑time inference API.

The goal is to show, end‑to‑end, how to:

- Clean and preprocess raw network flow data.
- Train and compare classical ML models (Logistic Regression, Decision Tree, Random Forest, XGBoost).
- Evaluate intrusion detection performance with standard metrics.
- Expose a trained model as a REST API and test it with a replay client.

---

## 1. Project Overview

**Problem**
Detect malicious network traffic in the CICIDS2017 dataset by classifying each flow as **benign (0)** or **attack (1)**.

**Core Components**

- **Data pipeline** – Ingests raw CICIDS2017 CSV files, cleans them, creates labels, and saves a processed Parquet dataset.
- **Feature engineering** – Adds simple rate‑based features on top of the raw flow attributes.
- **Model training** – Trains baseline and advanced ML models for binary intrusion detection.
- **Evaluation** – Computes precision, recall, F1, and related metrics on a held‑out test set.
- **Deployment simulator** – FastAPI service that serves predictions, plus a replay client that streams flows to the API.

---

## 2. Repository Structure

- `data_raw/` – Raw CICIDS2017 CSV files (you download and place them here).
- `data_processed/` – Cleaned and merged datasets, e.g. `cicids2017_basic.parquet`.
- `outputs/models/` – Saved model and scaler artifacts used by the API.
- `experiments/` – Experiment configuration files (e.g. `baseline_binary.yaml`).
- `notebooks/` – Jupyter notebooks for EDA and additional experiments.
- `docker/` – Placeholder for potential future containerization (not used now).

**Source code** (`src/`):

- `src/data/`
	- `build_dataset.py` – Orchestrates the full preprocessing pipeline.
	- `ingest.py` – Finds and loads raw CSV files from `data_raw/`.
	- `preprocess.py` – Cleans data, creates labels, splits into train/val/test, and scales features.
- `src/features/`
	- `features.py` – Adds extra features (e.g., simple traffic rate features).
- `src/models/`
	- `baselines.py` – Baseline models (Logistic Regression, Decision Tree) and evaluation helpers.
	- `rf_xgb.py` – Advanced models (Random Forest, XGBoost) and evaluation helpers.
	- `train_baselines.py` – Main training script that ties everything together.
- `src/simulator/`
	- `server.py` – FastAPI inference service loading the trained model and scaler.
	- `replay_client.py` – Client that replays flows to the API at a configurable rate.
- `src/utils/`
	- `config.py` – Central paths (project root, data directories, outputs) and default split sizes.
	- `logging_utils.py` – Logging configuration and helper to get module‑level loggers.

---

## 3. Environment Setup

### 3.1. Python environment

From the project root (`d:/NetDefender`):

```bash
python -m venv .venv
source .venv/Scripts/activate  # on Windows Git Bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you are using PowerShell instead of Git Bash, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

### 3.2. Data placement

1. Download the CICIDS2017 CSV files from the official source.
2. Place all CSVs under `data_raw/` (filenames such as `Monday-WorkingHours.pcap_ISCX.csv`, etc.).

The preprocessing script will automatically discover them via `find_raw_csv_files()`.

---

## 4. Data Pipeline

The end‑to‑end preprocessing is orchestrated by `src/data/build_dataset.py`.

Run:

```bash
python -m src.data.build_dataset
```

### 4.1. Steps inside `build_dataset`

1. **Discover CSVs** – `find_raw_csv_files()` scans `data_raw/` for CICIDS2017 CSV files.
2. **Load flows** – `load_raw_flows()` reads all CSVs into a single pandas DataFrame.
3. **Basic cleaning** – `basic_cleaning()` handles missing/invalid values, normalizes column types, and removes obviously broken rows.
4. **Labeling** – `simple_binary_label()` adds a `binary_label` column:
	 - `0` → benign traffic.
	 - `1` → any attack type.
5. **Feature engineering** – `add_simple_rate_features()` computes simple rate‑based features (e.g., bytes/packet or flow‑level ratios).
6. **Save processed dataset** – `save_processed_dataset()` writes a Parquet file to `data_processed/`, by default `cicids2017_basic.parquet`.

After this step you have a clean, feature‑augmented dataset ready for modeling.

---

## 5. Model Training & Evaluation

The main training script is `src/models/train_baselines.py`. It performs splitting, scaling, training, evaluation, and artifact saving.

Run:

```bash
python -m src.models.train_baselines
```

### 5.1. Train/validation/test split and scaling

Inside `train_baselines.py`:

- The script loads `data_processed/cicids2017_basic.parquet`.
- `train_val_test_split()` splits the dataframe into train/validation/test sets, typically using default ratios from `src/utils/config.py`.
- `scale_numeric_features()` fits a scaler on the training numeric columns and applies it consistently to train/val/test, returning the fitted `scaler` object.
- `prepare_X_y()` separates features (`X`) and labels (`y`) for each split.

This ensures proper evaluation with no data leakage.

### 5.2. Baseline models

`train_baselines.py` trains two classical baselines:

- **Logistic Regression** (`train_logistic_regression`) – Linear classifier for the binary intrusion task.
- **Decision Tree** (`train_decision_tree`) – Non‑linear model that can capture feature interactions.

Both models are evaluated via `evaluate_model()`, which computes classification metrics (precision, recall, F1, etc.) on the test set and logs results.

### 5.3. Advanced models

The same script then trains more powerful ensemble models from `rf_xgb.py`:

- **Random Forest** (`train_random_forest`) – Ensemble of decision trees with bagging and feature subsampling.
- **XGBoost** (`train_xgboost`) – Gradient‑boosted decision tree model, strong on tabular data.

`evaluate_advanced_model()` computes similar metrics to compare these models against the baselines. Metrics (especially F1 on the attack class) are logged using the project’s logging utilities.

### 5.4. Saving artifacts

At the end of training:

- The best performing model (Random Forest) is serialized with `joblib.dump` to `outputs/models/rf_baseline.joblib`.
- The fitted feature scaler is saved to `outputs/models/scaler.joblib`.

These artifacts are later loaded by the inference API.

---

## 6. Inference API (Simulator)

The simulator exposes the trained model as a REST API using FastAPI.

### 6.1. Starting the API

Make sure you have run the training script at least once (so that `rf_baseline.joblib` and `scaler.joblib` exist), then start the server:

```bash
uvicorn src.simulator.server:app --reload --host 0.0.0.0 --port 8000
```

Notes:

- `0.0.0.0` is the **listen address** for the server, not the URL you open in the browser.
- From the same machine, always browse to `http://localhost:8000` or `http://127.0.0.1:8000` (and `http://localhost:8000/docs` for the docs).

This will:

- Load the model and scaler from `outputs/models/` at startup.
- Expose a `/predict` endpoint for inference.

### 6.2. `/predict` endpoint behavior

The endpoint is defined in `src/simulator/server.py` as:

- **Method**: `POST /predict`
- **Request body**: JSON object representing a **single network flow**, where keys are feature names and values are numeric or categorical fields (e.g., duration, bytes, packets, flags).
- **Processing steps**:
	1. Convert the JSON payload into a one‑row pandas DataFrame.
	2. Identify numeric columns and apply the saved scaler to those columns.
	3. Run the Random Forest model’s `predict_proba` and `predict` methods.
- **Response body**:
	- `prediction`: integer `0` (benign) or `1` (attack).
	- `probabilities`: list of class probabilities `[P(class=0), P(class=1)]`.

You can interactively test the API via FastAPI’s auto‑generated docs at:

- `http://localhost:8000/docs`

Use the **Try it out** button on `/predict` and paste an example JSON payload (you can obtain one from the processed dataset).

### 6.3. Ready‑made demo flows

To make demos and testing easier, you can generate two sample flows (one benign, one attack) as JSON files and send them directly to the API.

Generate the samples:

```bash
python -m src.generate_sample_flows
```

This creates:

- `outputs/sample_benign_flow.json` – a benign flow without the label.
- `outputs/sample_attack_flow.json` – an attack flow without the label.

For a demo:

1. Open `http://localhost:8000/docs`.
2. Open one of the JSON files and copy its contents.
3. Click **Try it out** on `/predict` and paste the JSON into the request body.
4. Click **Execute** and interpret the result:
	- `"prediction": 0` → benign/safe.
	- `"prediction": 1` → attack.

---

## 7. Replay Client

The replay client in `src/simulator/replay_client.py` simulates a stream of flows hitting the API.

Run (in a separate terminal with the virtual environment activated):

```bash
python -m src.simulator.replay_client
```

### 7.1. How it works

- Loads a data source, by default `data_processed/cicids2017_basic.parquet`.
- Iterates through the rows (flows) up to a configurable limit.
- Converts each row to a JSON dictionary and sends it as a `POST` request to `/predict`.
- Sleeps between requests to approximate a target rate (e.g. 10 requests per second).

Key parameters (function `replay()`):

- `api_url` – URL of the inference endpoint (default `http://localhost:8000/predict`).
- `source` – Optional path to a different processed dataset.
- `rate_hz` – Approximate number of flows per second to send.
- `limit` – Maximum number of flows to replay.

This script acts as a simple load generator to test the service under a small, realistic stream of traffic.

---

## 8. How to Run and Test Everything (Step‑by‑Step)

1. **Set up environment**
	 - Create and activate the virtual environment.
	 - Install dependencies using `pip install -r requirements.txt`.

2. **Prepare data**
	 - Place raw CICIDS2017 CSVs in `data_raw/`.
	 - Run `python -m src.data.build_dataset`.
	 - Confirm `data_processed/cicids2017_basic.parquet` was created.

3. **Train and evaluate models**
	 - Run `python -m src.models.train_baselines`.
	 - Check console logs for F1 scores and confirm that `outputs/models/rf_baseline.joblib` and `outputs/models/scaler.joblib` exist.

4. **Start the inference API**
	 - Run `uvicorn src.simulator.server:app --reload --host 0.0.0.0 --port 8000`.
	 - Open `http://localhost:8000/docs` in a browser.
	 - Use `/predict` to send a sample JSON flow and inspect the response.

5. **Run the replay client (optional demo)**
	 - In another terminal: `python -m src.simulator.replay_client`.
	 - Observe API responses/metrics (e.g. via log output, custom instrumentation, or adding prints in the client).

This sequence provides a complete end‑to‑end demonstration: raw data → processed dataset → trained model → REST API → simulated real‑time traffic.

---

## 9. Extensibility and Future Work

Some natural extensions for this project include:

- **Multi‑class classification** – Differentiate between specific attack types instead of a single binary label.
- **Richer feature engineering** – Add time‑window statistics, aggregation per source/destination, and protocol‑specific features.
- **Hyperparameter tuning** – Systematic search for better RF/XGBoost settings using the validation set.
- **Streaming integration** – Connect the API to real packet capture or NetFlow exporters instead of replaying from disk.
- **Monitoring & alerting** – Add metrics dashboards, alerting rules, and logging integration for production‑like environments.

---

## 10. License and Acknowledgements

- This project uses the **CICIDS2017** dataset from the Canadian Institute for Cybersecurity. Please respect their terms of use.
- The code is intended for educational and research purposes in network security and machine learning.
