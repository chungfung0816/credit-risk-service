import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_train = train.drop(columns=["defaulted"])
y_train = train["defaulted"]
X_test = test.drop(columns=["defaulted"])
y_test = test["defaulted"]

# 1. Train the winner on all the training data
model = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

# 2. The final test
guesses = model.predict(X_test)
print(
    "Recall:   ", round(recall_score(y_test, guesses), 2)
)  # recall customers really missed
print("Precision:", round(precision_score(y_test, guesses), 2))

# 3. Save the model to a file
joblib.dump(model, "model.joblib")

# 4. Load it back and use it on one customer
loaded = joblib.load("model.joblib")
one_customer = X_test.head(1)
chance = loaded.predict_proba(one_customer)[0, 1]
print("Chance this customer misses:", round(chance, 2))

# for third customers
three_customers = X_test.head(3)
chance = loaded.predict_proba(three_customers)[2, 1]
print("Chance the third customer misses:", round(chance, 2))
