#!/bin/bash
# start MLflow in the background
mlflow server \
    --backend-store-uri file:///app/mlruns \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5001 \
    --cors-allowed-origins "*" 


# wait for MLflow to be ready
sleep 5

# run Spark preprocessing
python3 /app/src/spark-nn/ingestion/spark_batch_ingest.py

# run training (use exec for proper signal handling)
exec python3 /app/src/spark-nn/training/train.py