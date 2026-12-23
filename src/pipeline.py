"""Leak-free customer churn pipeline comparing Logistic Regression,
Random Forest, and a regularized TensorFlow/Keras MLP on a reproducible
synthetic SaaS dataset (educational benchmark, zero fabricated metrics).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_dataset(n: int = 1500, seed: int = 42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 48, size=n).astype(float)
    monthly_fee = rng.uniform(15.0, 140.0, size=n)
    support_tickets = rng.poisson(1.8, size=n).astype(float)
    login_days_30 = rng.integers(0, 31, size=n).astype(float)
    autopay = rng.integers(0, 2, size=n).astype(float)
    X = np.column_stack([tenure, monthly_fee, support_tickets, login_days_30, autopay])
    logit = -0.5 - 0.06 * tenure + 0.018 * monthly_fee + 0.55 * support_tickets - 0.11 * login_days_30 - 0.7 * autopay
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob).astype(int)
    return X, y


def eval_probs(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "f1": round(float(f1_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
    }


def run_benchmark(out_json: str | None = None, epochs: int = 18):
    X, y = make_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    # Fit scaler strictly on training split to prevent leakage.
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    lr = LogisticRegression(random_state=42).fit(X_tr_s, y_tr)
    rf = RandomForestClassifier(n_estimators=120, random_state=42).fit(X_tr_s, y_tr)

    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_tr_s.shape[1],)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.004), loss="binary_crossentropy")
    model.fit(X_tr_s, y_tr, epochs=epochs, batch_size=32, verbose=0)
    mlp_probs = model.predict(X_te_s, verbose=0).ravel()

    report = {
        "dataset": "synthetic_saas_churn_n1500_seed42",
        "logistic_regression": eval_probs(y_te, lr.predict_proba(X_te_s)[:, 1]),
        "random_forest": eval_probs(y_te, rf.predict_proba(X_te_s)[:, 1]),
        "keras_mlp": eval_probs(y_te, mlp_probs),
    }
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark("results.json"), indent=2))
