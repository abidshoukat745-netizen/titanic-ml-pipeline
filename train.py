# train.py
# Train the model and track everything with MLflow

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from preprocess import preprocess

# ── Load data ──────────────────────────────────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df  = pd.read_csv(url)

X = preprocess(df)
y = df["Survived"]

# ── Split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scale ──────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── MLflow ─────────────────────────────────────────────────
mlflow.set_experiment("titanic_survival")

params = {
    "n_estimators": 100,
    "max_depth":    5,
    "random_state": 42
}

with mlflow.start_run(run_name="random_forest_v1"):

    # Train
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)

    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=["Died","Survived"]))

    # Log to MLflow
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.sklearn.log_model(model,  "model")
    mlflow.sklearn.log_model(scaler, "scaler")

    mlflow.set_tag("dataset", "titanic")
    mlflow.set_tag("model_type", "random_forest")

    run_id = mlflow.active_run().info.run_id
    print(f"\nRun ID: {run_id}")
    print("Open MLflow UI: mlflow ui")