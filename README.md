# TF Churn Guard

A reproducible **TensorFlow / Keras & scikit-learn** tabular churn-modeling benchmark comparing a regularized neural MLP against Logistic Regression and Random Forest baselines on a leak-free stratified dataset.

## Research Question & Honest Results
**Question:** Does a regularized Keras MLP outperform classical linear and tree baselines on a 5-feature synthetic SaaS churn dataset (`n=1,500`, `seed=42`)?

| Model | Accuracy | F1 Score | ROC-AUC | Brier Score (lower is better) |
|---|---|---|---|---|
| **Logistic Regression** | **0.8213** | **0.5839** | **0.8432** | **0.1298** |
| Keras MLP (32-16-1 + Dropout) | 0.8080 | 0.5663 | 0.8315 | 0.1361 |
| Random Forest (120 trees) | 0.7813 | 0.5060 | 0.7658 | 0.1601 |

**Honest Finding:** Because the synthetic churn data-generating process is dominated by smooth linear log-odds across 5 numeric features, Logistic Regression slightly outperformed both the Keras MLP and Random Forest in discrimination (`ROC-AUC`) and probability calibration (`Brier`). Neural complexity is not automatically superior on small tabular datasets.

## Pipeline Flowchart
```mermaid
flowchart TD
  A["make_dataset(n=1500, seed=42)"] --> B["Stratified 75/25 Train/Test Split"]
  B --> C["Fit StandardScaler on Train ONLY"]
  C --> D["Transform Train & Test Splits"]
  D --> E["Logistic Regression Baseline"]
  D --> F["Random Forest Baseline (120 trees)"]
  D --> G["Keras MLP (Dense 32 -> Dropout 0.2 -> Dense 16 -> Sigmoid)"]
  E --> H["eval_probs(): Acc, F1, ROC-AUC, Brier"]
  F --> H
  G --> H
  H --> I["Save results.json Report"]
```

## Setup & Tests
```bash
pip install -r requirements.txt
python -m pytest -v
python src/pipeline.py
```

## License
MIT License — Copyright (c) 2026 Sathiyapriya S.
