# .venv\Scripts\python -m pip install scikit-learn

import pandas as pd
from sklearn.model_selection import train_test_split

customers = pd.read_csv("data/clean_customers.csv")

# Split the whole table: 80% for training, 20% for the test
# stratify keeps the share of missed payments the same in both groups, about 22%
train, test = train_test_split(
    customers, test_size=0.2, stratify=customers["defaulted"], random_state=42
)

# to test both group train and group test have the same share of missed payments, about 22%
print(train["defaulted"].mean())
print(test["defaulted"].mean())


print("Training:", train.shape)
print("Test:", test.shape)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("Saved data/train.csv and data/test.csv")
