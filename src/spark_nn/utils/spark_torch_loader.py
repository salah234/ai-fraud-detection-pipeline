import torch
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder \
    .appName("Fraud-Data-Loader") \
    .config("spark.driver.memory", "8g") \
    .getOrCreate()

def load_parquet_to_dataloader(
    parquet_path: str, 
    feature_col: str = "scaledFeatures", 
    label_col: str = "isFraud", 
    batch_size: int = 64, 
    shuffle: bool = True,
    balanced_sampling: bool = False # To combat class imbalance if still there after eda and data preprocessing
):
    df = spark.read.parquet(str(parquet_path))
    
    # Drop nulls to be safe
    df = df.na.drop(subset=[feature_col, label_col])
    
    # Convert Spark vector column to list
    features = df.select(feature_col).rdd.map(lambda row: row[0].toArray().tolist()).collect()
    labels   = df.select(label_col).rdd.map(lambda row: float(row[0])).collect()
    
    # Convert to tensors
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
    
    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)
    
    dataset = TensorDataset(X, y)
    if balanced_sampling:
        labels_tensor = y.squeeze().long()

        class_counts = torch.bincount(labels_tensor)
        class_weights = 1.0 / class_counts.float()

        sample_weights = class_weights[labels_tensor]

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)


    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)