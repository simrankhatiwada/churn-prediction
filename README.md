# Telco Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to leave,
served through a FastAPI endpoint.

## Problem
Companies lose money when customers leave. This model estimates each customer's
churn probability so a company can act early.

## Data
Telco Customer Churn dataset from Kaggle (7,043 customers, 21 columns).
Download it from Kaggle and place it next to the notebook to rerun the analysis.

## What I did
1. Explored and cleaned the data (fixed `TotalCharges`, which was stored as text with hidden blanks)
2. Split into training and test sets (80/20, stratified)
3. Compared KNN, Logistic Regression and Decision Tree using 5-fold cross-validation
4. Chose Logistic Regression (CV accuracy 0.802)
5. Found that the data is imbalanced (about 73% stay, 27% leave), so accuracy alone was misleading
6. Used `class_weight="balanced"` to catch more churners
7. Saved the full pipeline (encoding, scaling, model) with joblib and served it with FastAPI

## Results (test set, 1,407 customers)

| Model | Accuracy | Recall (churners) | Precision (churners) |
|---|---|---|---|
| Logistic Regression | 0.804 | 0.57 | 0.65 |
| Logistic Regression, balanced | 0.726 | 0.80 | 0.49 |

The balanced model catches many more churners but also flags more loyal customers.
Which is better depends on the cost of each mistake.

## Run the API
    pip install -r requirements.txt
    python -m uvicorn main:app --reload

Open http://127.0.0.1:8000/docs and try `POST /predict`.

## Example
A short-tenure, month-to-month customer returned a churn probability of 0.853.
A long-tenure, two-year-contract customer returned about 0.15.

## What I learned
- Always split before preprocessing
- Compare models with cross-validation and use the test set once
- Check recall of the important class on imbalanced data

## Next steps
- Tune the decision threshold
- Try other models and feature engineering
- Connect the API to a Node.js/Express backend


## Example
![API demo](images/api-demo.png)

