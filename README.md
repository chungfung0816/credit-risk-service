# Credit risk service

Predicts which credit card customers are likely to miss their next payment, and serves the risk score through a web API.

**In short:** I compared three models on what their mistakes would cost a bank, chose a random forest, and put it behind a tested API.

## The problem

A bank wants to know early who may miss a payment, so it can contact them in time. Two mistakes are possible:

- **Missing a customer who will not pay:** expensive for the bank.
- **A false alarm:** wastes staff time and bothers a good customer.

## The data

[Credit card clients dataset](https://huggingface.co/datasets/scikit-learn/credit-card-clients): 30,000 customers with their credit limit, age, 6 months of payment history, bills and payments. About 22% missed the next payment.

## How I built it

| Step | File | What I did and why |
|---|---|---|
| 1. Explore | `explore.py` | Loaded the data and checked how many customers missed a payment |
| 2. Clean | `clean.py` | Removed the ID column and 35 repeated rows, and grouped unexplained codes into "other" |
| 3. Split | `split.py` | Kept 20% of customers for testing, with the same share of missed payments in both groups |
| 4. First model | `train.py` | Trained a logistic regression and compared it with a simple baseline |
| 5. Compare | `compare.py` | Compared three models on a separate validation set |
| 6. Final model | `final.py` | Trained the winner on all the training data, tested it and saved it |
| 7. Serve | `api.py` | Built an API that checks the input and returns a risk score |
| 8. Test | `test_api.py` | Wrote automated tests for good and bad requests |
| 9. Package | `Dockerfile` | Packed the API and model into a container with the same scikit-learn version used for training |
| 10. Neural network | `neural.py` | Trained a small PyTorch network and compared it with the random forest |
| 11. SQL | `queries.py` | Loaded the data into SQLite and compared customer groups |

## Why accuracy was not enough

A model that says "everyone will pay" is right 78% of the time but catches nobody. My first logistic regression reached 81% accuracy, yet it caught only 25% of the customers who missed a payment. So I looked at these instead:

- **Recall:** of the customers who missed, how many did the model catch?
- **Precision:** of the customers it flagged, how many really missed?
- **Cost:** what would the mistakes cost the bank?

## How I chose the random forest

I assumed that each customer the model fails to catch costs RM5,000 and each false alarm costs RM500. These are example figures, not real bank data.

Results on 4,795 validation customers:

| Model | Recall | Precision | Not caught | False alarms | Total cost |
|---|---|---|---|---|---|
| Logistic regression | 0.23 | 0.70 | 818 | 102 | RM4,141,000 |
| Logistic regression, balanced | 0.64 | 0.38 | 382 | 1,103 | RM2,461,500 |
| **Random forest, balanced** | 0.61 | 0.48 | 409 | 701 | **RM2,395,500** |

- **Logistic regression** rarely raised false alarms but failed to catch most of the customers who missed.
- **Balanced logistic regression** had the highest recall, but its extra false alarms cost more than the extra customers it caught.
- **Random forest** caught almost as many with far fewer false alarms, so its total cost was lowest.

The gap between the last two is small, so different cost assumptions could change the winner.


Why choose the random forest and not the model with the highest recall?

Because recall counts only the customers you catch and ignores false alarms. A model that flags everyone gets a perfect recall of 1.0, but it's useless. So we chose by total cost to the bank.


## Final result

On 5,993 test customers that the final model did not train on:

| Recall | Precision |
|---|---|
| 0.60 | 0.48 |

This is close to the validation result, which suggests the model works about as well on new customers.

## Tools

| Tool | Used for |
|---|---|
| Python | All the code |
| pandas | Loading and cleaning the data |
| scikit-learn | Splitting the data, training and scoring the models |
| joblib | Saving and loading the trained model |
| FastAPI and uvicorn | Building and running the API |
| pytest | Automated tests |
| PyTorch | Training the neural network |
| SQLite | Asking questions with SQL |
| Docker | Packaging the API |

## API example

Send a customer to `POST /predict` and get back:

    {"risk_score": 0.81, "flagged": true}

A customer is flagged when the score is above 0.5. Requests with missing or wrong values are rejected with a 422 error.

## How to run it (Windows)

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python explore.py
    .venv\Scripts\python clean.py
    .venv\Scripts\python split.py
    .venv\Scripts\python compare.py
    .venv\Scripts\python final.py
    .venv\Scripts\python -m pytest
    .venv\Scripts\python -m uvicorn api:app

Then open http://127.0.0.1:8000/docs to try it.

## How to run it with Docker

Run `final.py` first, because it creates `model.joblib`. Then:

    docker build -t credit-risk .
    docker run --rm -p 127.0.0.1:8000:8000 credit-risk

## Limits and next steps

- The model still fails to catch about 4 in 10 customers who miss a payment.
- The risk score is for ranking customers. It is not an exact probability.
- It uses sex, age and marital status. A real bank would need to check that this is fair and legal.
- Next: try other cut-off points than 0.5, compare with a PyTorch neural network, package it with Docker and deploy it to AWS.

## Part of a series

1. **Credit risk service** (this project): predicts who may miss a payment
2. **Credit risk assistant** (planned): answers questions from credit policy documents
3. **Credit risk platform** (planned): retrains and monitors this model automatically

