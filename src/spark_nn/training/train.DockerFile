FROM python:3.11

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y default-jdk

# Copy only code and raw data
COPY src ./src
COPY data/raw /app/data/raw 
COPY data/processed /app/data/processed
# Get the parquets for preprocessing

# Start script for doing preprocessing, mlflow server and training
COPY src/spark_nn/scripts/mlflow_start.sh /app/start.sh
RUN chmod +x /app/start.sh

# Default command
CMD ["/app/start.sh"]