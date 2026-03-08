# 🛡️ Real‑Time AI Fraud Detection Pipeline

A prototype system combining **Apache Spark**, **deep learning**, and **stream processing** to detect fraudulent transactions as they occur.

**Goal:** ingest streaming financial data, train/serve a neural‑network-based model, and score transactions in real-time with low latency.  
> **Problem type:** Binary classification (fraud / non-fraud)

---

## 📂 Project Structure
```bash
project-spark-nn/
├─ data/
│ ├─ raw/ # Raw transaction CSV/JSON files
│ └─ processed/ # Cleaned, encoded, and scaled data
├─ src/
│ ├─ preprocessing/ # Data cleaning & feature engineering scripts
│ ├─ model/
│ │ ├─ train.py # Training script
│ │ └─ evaluate.py # Evaluation & metrics
│ ├─ inference/
│ │ └─ inference.py # Real-time scoring
│ └─ ingestion/ # Streaming ingestion scripts
├─ models/ # Saved PyTorch or ML models
├─ notebooks/ # EDA & prototyping notebooks
└─ tests/ # Unit & integration tests
```

🛠️ Development Workflow
2. Data Collection & Preparation
```bash
# Place raw CSV/JSON data in:
data/raw/

# Run preprocessing scripts:
python src/preprocessing/preprocess.py

# Processed files will be saved to:
data/processed/
```

Steps:

Clean missing values

Encode categorical fields

Scale numerical features

Use Spark DataFrames for scalability; see notebooks/prep.ipynb.

3. Exploratory Analysis
```bash
# Launch Jupyter notebooks
jupyter notebook notebooks/
```

Visualize transaction distributions

Identify fraud patterns

Prototype feature transformations

Try different NN architectures (PyTorch/TensorFlow)


4. Model Training
```bash
# Train the neural network
python src/model/train.py
```

Save best model to models/ai_fraud_nn.pt

Include hyperparameter tuning and validation

Use Spark MLlib or custom PyTorch NN with spark-submit for cluster training.

5. Real‑Time Scoring Pipeline
```bash
# Run streaming ingestion & inference
spark-submit src/ingestion/streaming.py
```

Steps:

Connect to Kafka topic transactions

Apply same feature transformations as training

Load saved model and score each record

Output results to Kafka, database, or dashboard

Deploy as Docker container or via Kubernetes.

6. Evaluation & Monitoring
```bash
# Run evaluation scripts on hold-out data
python src/model/evaluate.py
```

Track metrics over time: Accuracy, AUC, Precision, Recall, F1

Monitor throughput, latency, and model drift (Prometheus/Grafana)

7. Deployment
```bash
# Build Docker image
docker build -t fraud-detection:latest .

# Launch services with Docker Compose
docker-compose up
```

Optionally deploy on Kubernetes with Helm charts

8. Testing
```bash
# Unit tests
pytest tests/

# Integration tests with lightweight Kafka
pytest tests/integration/
```

9. Metrics of Baseline Neural Network Model for Fraud Detection

**Optimal Threshold (F1-based):** 0.95 

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.9984 |
| AUC       | 0.9993 |
| Precision | 0.4445 |
| Recall    | 0.9955 |
| F1 Score  | 0.6146 |

Precision and F1-Score could be improved with SMOTE but decided to roll with Weighted random sampling to improve metrics from previous runs.