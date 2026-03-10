# Validation and Testing of Neural Network
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1])) 
import torch 
import torch.nn as nn
from torch.nn import BCEWithLogitsLoss, ReLU
from torch.optim import Adam
import mlflow
from utils.spark_torch_loader import load_parquet_to_dataloader
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from models.aifraudmodel import AIFraudNN
import numpy as np
import os


BASE_DIR = Path(__file__).resolve().parents[2]
print(BASE_DIR)
model_path = BASE_DIR / "spark_nn" / "models" / "ai_fraud_nn.pt"


mlflow.set_experiment("Test/Inference-Model")
parquet_path = os.environ.get("TEST_PARQUET", "/app/src/spark_nn/inference/test_scaled.parquet")
test_dataloader = load_parquet_to_dataloader(parquet_path, shuffle=False)
# General Distribution to learn new patterns


model_inference = AIFraudNN(input_size=6)

model_inference.load_state_dict(torch.load(f=model_path))


model_inference.eval()
all_features, all_labels = [], []
for x, y in test_dataloader:
    all_features.append(x)
    all_labels.append(y)

X = torch.cat(all_features)
y = torch.cat(all_labels)

# Split into validation (for threshold tuning) and final test
val_X, test_X, val_y, test_y = train_test_split(X, y, test_size=0.8, random_state=42)

# Find optimal threshold using validation set
val_probs = []
with torch.no_grad():
    for i in range(0, len(val_X), 64):
        batch_X = val_X[i:i+64]
        outputs = model_inference(batch_X)
        prob = torch.sigmoid(outputs)
        val_probs.extend(prob.cpu().numpy().flatten())

val_labels = val_y.numpy().flatten()

# Tune threshold for best F1 (Validation)
best_f1 = 0
best_thresh = 0.5
for t in np.linspace(0.1, 0.9, 81):
    preds = (np.array(val_probs) >= t).astype(int)
    f1 = f1_score(val_labels, preds)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print("Optimal threshold found:", best_thresh) # Good but see if 0.9 - 1 be a better threshold


# Testing
all_y_probs, all_y_pred, all_y_labels = [], [], []
with torch.no_grad():
    for x, y in test_dataloader:
        outputs = model_inference(x)

        prob = torch.sigmoid(outputs)

        preds = (prob >= 0.95).float()

        all_y_probs.extend(prob.cpu().numpy().flatten())
        all_y_pred.extend(preds.cpu().numpy().flatten())
        all_y_labels.extend(y.cpu().numpy().flatten())
accuracy = accuracy_score(all_y_labels, all_y_pred)
auc = roc_auc_score(all_y_labels, all_y_probs)
precision = precision_score(all_y_labels, all_y_pred)
recall = recall_score(all_y_labels, all_y_pred)
f1 = f1_score(all_y_labels, all_y_pred)
print(f"Test Accuracy: {accuracy:.4f}") 
print(f"Test AUC: {auc:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")
print(f"Test F1: {f1:.4f}")
with mlflow.start_run():
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_auc", auc)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_f1", f1)
