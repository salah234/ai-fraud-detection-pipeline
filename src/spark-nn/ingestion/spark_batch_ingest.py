from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
import pickle
from pathlib import Path


spark_session = SparkSession.builder.appName('Fraud-Data-Batch-Ingestion').config("spark.driver.memory", "8g").config("spark.executor.memory", "8g").getOrCreate() # Gets existing spark session abd starts spark engine

processed_parquet = spark_session.read.parquet("/Users/salahm2130/Desktop/Projects/project-spark-nn/data/processed/processed_data.parquet")

processed_parquet = processed_parquet.drop("type", "isFlaggedFraud") # isFraud captures isFlaggedFraud

train_df, test_df = processed_parquet.randomSplit([0.7, 0.3], seed=42) # 70/30 split 

feature_cols = ['encoded_type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                'oldbalanceDest', 'newbalanceDest']

vec_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol='features',
    handleInvalid='skip'
) # Features is vector column

train_vec = vec_assembler.transform(train_df)
test_vec = vec_assembler.transform(test_df)

scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures') 
scaler_train_model = scaler.fit(train_vec)

train_df = scaler_train_model.transform(train_vec)
test_df = scaler_train_model.transform(test_vec)


scaler_path = Path("project-spark-nn/src/spark-nn/models/scaler.pkl")
scaler_path.parent.mkdir(parents=True, exist_ok=True)

scaler_train_model.write().overwrite().save(str(scaler_path)) # Path String

train_df.write.mode("overwrite").parquet("project-spark-nn/src/spark-nn/training/train_scaled.parquet")
test_df.write.mode("overwrite").parquet("project-spark-nn/src/spark-nn/inference/test_scaled.parquet")


train_path = Path("project-spark-nn/src/spark-nn/training/train_scaled.parquet")
test_path = Path("project-spark-nn/src/spark-nn/inference/test_scaled.parquet")

print(train_path.exists())  # True if train Parquet was written
print(test_path.exists())   # True if test Parquet was written

print(list(train_path.iterdir()))
print(list(test_path.iterdir()))