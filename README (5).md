# Loan Approval Predictor

A Streamlit app that predicts whether a loan application would be approved, using a Decision Tree. Built by Precious Atanda for the Elevvo Pathways Machine Learning internship (Level 2, Task 2).

**Live app:** [precious-loan-approval.streamlit.app](https://precious-loan-approval.streamlit.app/)

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `features.py` | Feature engineering, shared by training and the app |
| `train.py` | Trains the model and saves `model.joblib` |
| `model.joblib` | The trained Decision Tree |
| `loan_approval_dataset.csv` | Training data (Kaggle) |
| `requirements.txt` | Exact package versions |

## Run it on your computer

Use Python 3.13.

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Results

- 5-fold cross-validation accuracy: 99.9%
- Test set: 854 of 854 applications classified correctly

The approvals in this dataset follow a few fixed rules, which the tree learns almost exactly. Real lending data is messier, so this score should not be expected there. This is a learning project, not lending advice.
