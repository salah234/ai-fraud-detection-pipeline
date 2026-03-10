
import pytest
import torch
from pyspark.sql import SparkSession
from pyspark.ml.feature import StandardScalerModel
from pathlib import Path
from src.spark_nn.models.aifraudmodel import AIFraudNN

@pytest.fixture(scope="module")
def spark_session():
    spark = SparkSession.builder \
        .appName("Fraud-Data-Test") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()
    yield spark
    spark.stop()

@pytest.fixture
def test_df(spark_session):
    path = Path("src/spark_nn/inference/test_scaled.parquet")
    df = spark_session.read.parquet(str(path))
    return df

@pytest.fixture

def scaler_model():
    scaler_path = Path("src/spark_nn/models/scaler")  # relative to project root
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler folder not found at {scaler_path.resolve()}")
    return StandardScalerModel.load(str(scaler_path))

@pytest.fixture
def model():
    # Adjust input size to match your scaled features vector
    input_size = 6  # number of features after VectorAssembler
    model = AIFraudNN(input_size=input_size)
    model.eval()
    return model

def test_pipeline_integration(test_df, scaler_model, model):
    """
    End-to-end test: read preprocessed parquet -> extract features -> model inference
    """
    # Convert Spark 'scaledFeatures' column to tensor
    features_rdd = test_df.select("scaledFeatures").rdd.map(lambda row: row.scaledFeatures.toArray())
    features_tensor = torch.tensor(features_rdd.collect(), dtype=torch.float32)
    
    # Model inference
    with torch.no_grad():
        output = model(features_tensor)
    
    # Checks
    assert output is not None
    assert output.shape[0] == features_tensor.shape[0]  # batch size matches
    assert output.shape[1] == 1  # single output per sample
    assert torch.isfinite(output).all()