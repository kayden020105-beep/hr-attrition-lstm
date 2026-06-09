# HR Attrition Analysis — LSTM Neural Network

LSTM-based binary classification model predicting employee attrition on the IBM HR Analytics dataset (1,470 records, 35 features). Achieved **82% accuracy** and **AUC-ROC 0.78** on a stratified holdout. Developed as a Machine Learning module project at Bennett University.

## Results

| Metric | Value |
|--------|-------|
| Accuracy | **82%** |
| AUC-ROC | **0.78** |
| Precision (Attrition=Yes) | 0.71 |
| Recall (Attrition=Yes) | 0.64 |
| F1-Score | 0.67 |

**Top attrition drivers identified:** Overtime, Job Level, Tenure (Years at Company)

## Tech Stack

- Python 3.11, TensorFlow 2.15, Keras
- scikit-learn (preprocessing, class weighting, metrics)
- pandas, NumPy, Matplotlib, Seaborn

## Project Structure

```
hr-attrition-lstm/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR dataset (public)
├── src/
│   ├── preprocess.py     # Feature engineering & encoding
│   ├── model.py          # LSTM architecture definition
│   └── evaluate.py       # Metrics, confusion matrix, SHAP
├── models/
│   └── lstm_attrition.keras   # Saved model weights
├── reports/
│   ├── classification_report.txt
│   └── feature_importance.png
├── notebooks/
│   └── hr_attrition_full_analysis.ipynb  # End-to-end walkthrough
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/kaydenrodrigues/hr-attrition-lstm.git
cd hr-attrition-lstm
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download dataset (link in notebook) → place in data/
# Then run:
python src/preprocess.py
python src/model.py
python src/evaluate.py
```

## Model Architecture

```
Input (35 features, reshaped as sequences)
  │
  ▼
LSTM(64 units, return_sequences=False)
  │
Dropout(0.3)
  │
Dense(32, relu)
  │
Dropout(0.2)
  │
Dense(1, sigmoid)  ──► Attrition probability
```

Class imbalance handled via `class_weight` in `model.fit()` (scikit-learn `compute_class_weight`).

## Business Recommendation (Faculty Presentation)

1. **Overtime** is the single strongest attrition predictor — HR should audit departments where >40% of employees report overtime.
2. **Job Level 1–2** employees leave at 2.3× the rate of senior employees — structured career path discussions at 12 months could reduce churn.
3. **Tenure < 3 years** is high-risk window — targeted retention incentives (mentoring, role rotation) recommended in years 1–2.

## Author

**Kayden Rodrigues** — BBA Business Analytics, Bennett University  
[LinkedIn](https://linkedin.com/in/kaydenrodrigues) | [GitHub](https://github.com/kaydenrodrigues)
