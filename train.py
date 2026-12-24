import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# 1. Separate the clues (X) from the answer (y)
X_train = train.drop(columns=["defaulted"])
y_train = train["defaulted"]
X_test = test.drop(columns=["defaulted"])
y_test = test["defaulted"]

# 2. Build the model and let it learn
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)

# 3. Guess the answers for customers it has never seen
guesses = model.predict(X_test)

# 4. Mark the test
# the model got 4,874 of 5,993 customers right, and 4,874 / 5,993 = 0.8133
print("Model accuracy:", round((guesses == y_test).mean(), 4))
# the lazy model only consider everyone pay (0) is TRUE, so if (1) is FALSE
print("Lazy accuracy:", round((y_test == 0).mean(), 4))

missed = y_test == 1
flagged = guesses == 1
print("Customers who missed:", missed.sum())  # total 1326
print("Caught by the model:", (missed & flagged).sum())  # 331
print("False alarms:", (~missed & flagged).sum())  # 124
