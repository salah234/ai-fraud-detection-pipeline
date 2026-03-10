import torch
from src.spark_nn.models.aifraudmodel import AIFraudNN  # your model class

def test_model_save_load():
    model = AIFraudNN(input_size=6)
    model_load_path = "src/spark_nn/models/ai_fraud_nn.pt"
    
    # Load state dict
    model.load_state_dict(torch.load(model_load_path))
    model.eval()  # set to evaluation mode
    
    # Check some property, e.g., parameters exist
    params = list(model.parameters())
    assert len(params) > 0



def test_training_step():
    model = AIFraudNN(input_size=6)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    X_batch = torch.randn(4, model.linear1.in_features)  # small random batch
    y_batch = torch.randint(0, 2, (4, 1), dtype=torch.float32)
    
    model.train()
    optimizer.zero_grad()
    outputs = model(X_batch)
    loss = criterion(outputs, y_batch)
    loss.backward()
    optimizer.step()
    
    # Check loss is a scalar
    assert loss.item() > 0