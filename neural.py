# .venv\Scripts\python -m pip install torch

import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.manual_seed(42)

train = pd.read_csv("data/train.csv")
X = train.drop(columns=["defaulted"])
y = train["defaulted"]

# 1. The same validation customers as compare.py, so the comparison is fair
X_learn, X_val, y_learn, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Scale the features, then turn the tables into tensors
scaler = StandardScaler()
X_learn_t = torch.tensor(scaler.fit_transform(X_learn), dtype=torch.float32)
X_val_t = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
y_learn_t = torch.tensor(y_learn.to_numpy(), dtype=torch.float32).unsqueeze(1)

# 3. Build a small neural network: 23 features in, 1 score out
model = nn.Sequential(
    nn.Linear(23, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

# 4. Missed payments count about 3.5 times more, like class_weight="balanced"
weight = torch.tensor([3.5])
loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 5. Learn: guess, measure the error, adjust, repeat
for epoch in range(1, 201):
    loss = loss_function(model(X_learn_t), y_learn_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print("Epoch", epoch, "loss", round(loss.item(), 3))

# 6. Score it on the validation customers
with torch.no_grad():
    scores = torch.sigmoid(model(X_val_t)).squeeze().numpy()
guesses = (scores > 0.5).astype(int)

not_caught = ((y_val == 1) & (guesses == 0)).sum()
false_alarms = ((y_val == 0) & (guesses == 1)).sum()
print("Recall:   ", round(recall_score(y_val, guesses), 2))
print("Precision:", round(precision_score(y_val, guesses), 2))
print("Not caught:", not_caught)
print("False alarms:", false_alarms)
print("Neural network costs RM", not_caught * 5000 + false_alarms * 500)
