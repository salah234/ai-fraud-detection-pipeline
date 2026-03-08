from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
import pickle



spark_session = SparkSession.builder.appName('Fraud-Data-Batch-Ingestion').getOrCreate() # Gets existing spark session abd starts spark engine

processed_parquet = spark_session.read.parquet("/Users/salahm2130/Desktop/Projects/project-spark-nn/data/processed/processed_data.parquet")

processed_parquet = processed_parquet.drop("type", "isFlaggedFraud") # isFraud captures isFlaggedFraud

train_df, test_df = processed_parquet.randomSplit([0.7, 0.3], seed=42) # 70/30 split 

feature_cols = ['type_encoded', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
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

