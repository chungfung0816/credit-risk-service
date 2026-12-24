from pathlib import Path

import pandas as pd

URL = "https://huggingface.co/datasets/scikit-learn/credit-card-clients/resolve/main/UCI_Credit_Card.csv"
FILE = Path("data/credit_card_clients.csv")

# Download the data the first time only
if not FILE.exists():
    FILE.parent.mkdir(exist_ok=True)
    pd.read_csv(URL).to_csv(FILE, index=False)

customers = pd.read_csv(FILE)

print("Rows and columns:", customers.shape)
print(
    "Share who missed the next payment:", customers["default.payment.next.month"].mean()
)
print(customers[["ID", "LIMIT_BAL", "AGE", "PAY_0"]].head())

print(
    customers["default.payment.next.month"].value_counts()
)  # 0 means paid, 1 not paid
