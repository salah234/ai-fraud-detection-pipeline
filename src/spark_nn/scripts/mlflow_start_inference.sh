#!/bin/bash
set -e


export PYTHONPATH=/app/src/spark-nn:$PYTHONPATH
if [ "$USE_MLFLOW" = "1" ]; then
    echo "Starting MLflow server..."
    mlflow server --backend-store-uri file:///app/mlruns \
                  --default-artifact-root ./mlruns \
                  --host 0.0.0.0 \
                  --port 5001
else
    echo "Running inference script..."
    python3 src/spark-nn/inference/inference.py
fi