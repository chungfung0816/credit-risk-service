import pandas as pd

customers = pd.read_csv("data/credit_card_clients.csv")
print("Before:", customers.shape)
print(customers["EDUCATION"].value_counts())

# 1. Give the answer column a shorter name
customers = customers.rename(columns={"default.payment.next.month": "defaulted"})

# 2. Remove the ID column
customers = customers.drop(columns=["ID"])

# 3. Remove repeated rows
customers = customers.drop_duplicates()

# 4. Turn the unexplained education codes 0, 5 and 6 into 4 ("other")
customers["EDUCATION"] = customers["EDUCATION"].replace([0, 5, 6], 4)

# 5. YOUR TURN: turn the unexplained MARRIAGE code 0 into 3 ("other")
customers["MARRIAGE"] = customers["MARRIAGE"].replace(0, 3)

print("After:", customers.shape)  # column drop from 25 to 24 as ID is removed
print("Education codes:", sorted(customers["EDUCATION"].unique().tolist()))
print("Marriage codes:", sorted(customers["MARRIAGE"].unique().tolist()))

customers.to_csv("data/clean_customers.csv", index=False)
print("Saved data/clean_customers.csv")
