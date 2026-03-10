
import pytest
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScalerModel

# Paths
train_path = Path("src/spark_nn/training/train_scaled.parquet")
test_path = Path("src/spark_nn/inference/test_scaled.parquet")
scaler_path = Path("project-spark_nn/src/spark_nn/models/scaler")

@pytest.fixture(scope="module")
def spark():
    spark_session = SparkSession.builder \
        .appName("Test-Fraud-Preprocessing") \
        .master("local[2]") \
        .getOrCreate()
    yield spark_session
    spark_session.stop()

def test_parquet_files_exist():
    assert train_path.exists(), f"{train_path} does not exist"
    assert test_path.exists(), f"{test_path} does not exist"

def test_scaler_file_exists():
    assert scaler_path.exists(), f"{scaler_path} does not exist"

def test_train_test_split(spark):
    train_df = spark.read.parquet(str(train_path))
    test_df = spark.read.parquet(str(test_path))
    
    total_rows = train_df.count() + test_df.count()
    # Expect roughly 70/30 split
    train_ratio = train_df.count() / total_rows
    test_ratio = test_df.count() / total_rows
    assert 0.65 <= train_ratio <= 0.75, f"Train ratio out of expected range: {train_ratio}"
    assert 0.25 <= test_ratio <= 0.35, f"Test ratio out of expected range: {test_ratio}"

def test_feature_columns(spark):
    train_df = spark.read.parquet(str(train_path))
    expected_cols = ['features', 'scaledFeatures']
    for col in expected_cols:
        assert col in train_df.columns, f"{col} not found in train_df"

def test_scaler_model(spark):
    # Load the scaler
    scaler_model = StandardScalerModel.load(str(scaler_path))
    # Check input/output columns
    assert scaler_model.getInputCol() == 'features'
    assert scaler_model.getOutputCol() == 'scaledFeatures'