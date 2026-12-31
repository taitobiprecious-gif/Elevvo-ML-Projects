"""Train the Decision Tree and save it to model.joblib.

Run with:  python train.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from features import MODEL_FEATURES, build_features

HERE = Path(__file__).parent

# 1. Load and clean (column names and text values start with a space)
df = pd.read_csv(HERE / "loan_approval_dataset.csv", skipinitialspace=True)
df.columns = df.columns.str.strip()
df = df.rename(columns={"no_of_dependents": "dependents"})

# 2. Build the features and the target
X = build_features(df)
y = df["loan_status"].map({"Rejected": 0, "Approved": 1})

# 3. Same test split as the notebook
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Train. random_state makes the result repeatable.
model = DecisionTreeClassifier(random_state=42)
cv = cross_val_score(model, X_train, y_train, cv=5)
model.fit(X_train, y_train)

# 5. Evaluate
print(f"Cross-validation accuracy: {cv.mean():.4f}")
print(classification_report(
    y_test, model.predict(X_test), target_names=["Rejected", "Approved"], digits=4
))
print(export_text(model, feature_names=MODEL_FEATURES))

# 6. Save
joblib.dump(model, HERE / "model.joblib")
print("Saved model.joblib")
