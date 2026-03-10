import evidently 
import os
from dotenv import load_dotenv
from evidently import Report
from evidently.metrics import DatasetCorrelations, Accuracy, F1Score
from evidently.presets import DataDriftPreset
from evidently.ui.workspace import CloudWorkspace
from pyspark.sql import SparkSession

load_dotenv() 

TOKEN = os.getenv("EVIDENTLY_TOKEN")
ORG_ID = os.getenv("EVIDENTLY_ORG_ID")


# Increase memory for large dataset
spark = SparkSession.builder \
    .appName("Fraud-Monitoring") \
    .config("spark.executor.memory", "8g") \
    .config("spark.driver.memory", "8g") \
    .getOrCreate()

train_df = spark.read.parquet("src/spark_nn/training/train_scaled.parquet")
test_df = spark.read.parquet("src/spark_nn/inference/test_scaled.parquet")

# Need to convert to actual dataframes for optimization
train_pd = train_df.sample(fraction=0.05, seed=42).toPandas()
test_pd = test_df.sample(fraction=0.05, seed=42).toPandas()

report = Report(metrics=[
    DatasetCorrelations(),
    DataDriftPreset()
])

report.run(
    reference_data=train_pd, # Refer training data to make inferences on our test data and monitor from that.
    current_data=test_pd
)



