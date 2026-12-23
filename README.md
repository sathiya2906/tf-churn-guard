# tf-churn-guard

Reproducible **TensorFlow / Keras** binary churn-modeling benchmark comparing a regularized MLP against Logistic Regression and Random Forest baselines on a leak-free stratified split (`StandardScaler` fitted strictly on training rows).

## Research Question & Honesty Note
Does a small neural MLP outperform well-tuned linear/tree baselines on a 5-feature tabular churn dataset? Run `python src/pipeline.py` to generate exact local results in `results.json`.

## Setup & Tests
```bash
pip install -r requirements.txt
python -m pytest -v
python src/pipeline.py
```

## License
MIT License — Copyright (c) 2026 Sathiyapriya S.
