# Loan Approval Predictor

A Streamlit app that predicts whether a loan application would be approved, using a Decision Tree. Built by Precious Atanda for the Elevvo Pathways Machine Learning internship (Level 2, Task 2).

**Live app:** [precious-loan-approval.streamlit.app](https://precious-loan-approval.streamlit.app/)

## Files

| File | Purpose |
|---|---|
| `Loan_Approval_Prediction.ipynb` | Full analysis: cleaning, features, models and evaluation |
| `app.py` | The Streamlit app |
| `features.py` | Feature engineering, shared by training and the app |
| `train.py` | Trains the model and saves `model.joblib` |
| `model.joblib` | The trained Decision Tree |
| `loan_approval_dataset.csv` | Training data (Kaggle) |
| `requirements.txt` | Exact package versions |

## Run it on your computer

Use Python 3.13, and run these commands inside this folder.

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Results

| Model | Test accuracy (854 applications) |
|---|---|
| Decision Tree (used in the app) | 100% |
| Logistic Regression | 93.56% |

The Decision Tree's 5-fold cross-validation accuracy on the training data is 99.9%.

The approvals in this dataset follow a few fixed rules, which the tree learns almost exactly. Real lending data is messier, so this score should not be expected there. This is a learning project, not lending advice.
