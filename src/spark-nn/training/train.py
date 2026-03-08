import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1])) 
import torch 
import torch.nn as nn
from torch.nn import BCEWithLogitsLoss, ReLU
from torch.optim import Adam
import mlflow
from mlflow.models import infer_signature
from utils.spark_torch_loader import load_parquet_to_dataloader
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score # For classification since problem classification
from models.aifraudmodel import AIFraudNN



mlflow.set_experiment("ai_fraud_experiment")
mlflow.set_tracking_uri(uri="http://localhost:5001") # Where model tracking would be seen at

train_dataloader = load_parquet_to_dataloader("project-spark-nn/src/spark-nn/training/train_scaled.parquet", balanced_sampling=True)
for xb, yb in train_dataloader:
    print(xb[:2], yb[:2])
    break
# Grab one batch to see the input_size
# for batch_features, batch_labels in train_dataloader:
#     print("Features shape:", batch_features.shape)  # [batch_size, num_features]
#     print("Labels shape:", batch_labels.shape)      # [batch_size]
#     input_dim = batch_features.shape[1]            # Number of features
#     break


loss_function = BCEWithLogitsLoss()
input_dim = 6
model = AIFraudNN(input_size=input_dim)
learning_rate = 0.0001
optimizer = Adam(model.parameters(), lr=learning_rate)
EPOCHS = 20

with mlflow.start_run():
    # Log hyperparameters
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", 64)
    mlflow.log_param("input_dim", input_dim)
    for epoch in range(EPOCHS):
        model.train() # Train Mode
        epoch_loss = 0.0
        all_y_true, all_y_probs, all_y_pred = [], [], [] # For other metrics since need 1D Array for sklearn.
        epoch_correct, epoch_total = 0, 0
        for x_batch, y_batch in train_dataloader:
            optimizer.zero_grad()
            output = model(x_batch)
            loss = loss_function(output, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x_batch.size(0)

            prob_logits = torch.sigmoid(output)
            preds = (prob_logits >= 0.5).float()
            epoch_correct += (preds == y_batch).sum().item() # Gets Correctly identified samples 
            epoch_total += y_batch.size(0)

            all_y_true.append(y_batch.cpu())
            all_y_probs.append(prob_logits.detach().cpu())
            all_y_pred.append(preds.cpu())

        y_true = torch.cat(all_y_true).numpy().flatten()
        y_probs = torch.cat(all_y_probs).numpy().flatten()
        y_pred_labels = torch.cat(all_y_pred).numpy().flatten()

        avg_train_loss = epoch_loss / len(train_dataloader.dataset) # Metrics
        avg_train_acc = epoch_correct / epoch_total
        train_auc = roc_auc_score(y_true, y_probs)
        train_precision = precision_score(y_true, y_pred_labels, zero_division=0)
        train_recall = recall_score(y_true, y_pred_labels, zero_division=0)
        train_f1 = f1_score(y_true, y_pred_labels, zero_division=0)

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_train_loss:.6f}, "
              f"Acc: {avg_train_acc:.4f}, AUC: {train_auc:.4f}, "
              f"Precision: {train_precision:.4f}, Recall: {train_recall:.4f}, F1: {train_f1:.4f}")        
        mlflow.log_metric("train_loss", avg_train_loss, step=epoch) # Track training loss
        mlflow.log_metric("training_accuracy", avg_train_acc, step=epoch)
        mlflow.log_metric("train_auc", train_auc, step=epoch)
        mlflow.log_metric("train_precision", train_precision, step=epoch)
        mlflow.log_metric("train_recall", train_recall, step=epoch)
        mlflow.log_metric("train_f1", train_f1, step=epoch)


model_path = "src/spark-nn/models/ai_fraud_nn.pt"
torch.save(model.state_dict(), model_path)
mlflow.pytorch.log_model(model, artifact_path="model")

print('Trained NN model and saved model!')
# TOMORROW - DO