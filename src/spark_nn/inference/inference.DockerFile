FROM python:3.11

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y default-jdk

# Get PyTorch trained model and inference python script.
COPY src/spark_nn/models ./src/spark_nn/models
COPY src/spark_nn/inference ./src/spark_nn/inference
COPY src/spark_nn/scripts ./src/spark_nn/scripts 
COPY src/spark_nn/utils ./src/spark_nn/utils 

RUN chmod +x src/spark_nn/scripts/mlflow_start_inference.sh

CMD ["src/spark_nn/scripts/mlflow_start_inference.sh"]
