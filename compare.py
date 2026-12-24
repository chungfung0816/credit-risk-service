import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("data/train.csv")
X = train.drop(columns=["defaulted"])
y = train["defaulted"]

# 1. Set aside part of the training data as a practice exam
X_learn, X_val, y_learn, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. The models we want to compare
models = {
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "Logistic balanced": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced")
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=42
    ),
}

# 3. Train each one and score it on the practice exam
#   recall went up from 0.23 to 0.64, but precision fell from 0.70 to 0.38. It catches more people and also raises more false alarms.
for name, model in models.items():
    model.fit(X_learn, y_learn)
    guesses = model.predict(X_val)
    print(name)
    print("  Recall:   ", round(recall_score(y_val, guesses), 2))
    print("  Precision:", round(precision_score(y_val, guesses), 2))
    print("  Flagged:  ", guesses.sum(), "of", len(guesses))


# 4. Work out what each model costs the bank and pick the cheapest
costs = {}
for name, model in models.items():
    guesses = model.predict(X_val)
    not_caught = ((y_val == 1) & (guesses == 0)).sum()
    false_alarms = ((y_val == 0) & (guesses == 1)).sum()
    costs[name] = not_caught * 5000 + false_alarms * 500
    print(name, "costs RM", costs[name])

winner = min(costs, key=costs.get)
print("Winner:", winner)
