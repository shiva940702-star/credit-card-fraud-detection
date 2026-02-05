# Credit Card Fraud Detection System

A machine learning project to detect fraudulent credit card transactions using 284,807 transactions.

## 📊 Dataset

- **Total Transactions**: 284,807
- **Fraud Cases**: 492 (0.17%)
- **Features**: 30 (V1-V28 PCA-transformed + Amount + Time)
- **Class Imbalance**: 578:1 ratio

## 🔧 Models Trained

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 97.25% | 5.41% | 90.82% | 10.21% | 97.18% |
| **Random Forest** | **99.75%** | **40.09%** | 86.73% | **54.84%** | **98.66%** |
| XGBoost | 99.46% | 22.51% | 87.76% | 35.83% | 97.71% |

🏆 **Best Model**: Random Forest (F1-Score: 54.84%)

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

## 🚀 Usage

```bash
python src/main.py
```

## 📁 Project Structure

```
CREDIT CARD FRAUD DETECTION/
├── src/
│   └── main.py              # Main pipeline script
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── scaler.pkl
├── visualizations/
│   ├── eda_overview.png
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   └── feature_importance.png
├── creditcard.csv           # Dataset
├── requirements.txt
└── README.md
```

## 📈 Key Findings

1. **Class Imbalance**: Handled using SMOTE (Synthetic Minority Oversampling)
2. **Top Features**: V14, V4, V10, V17, V12 are most important for fraud detection
3. **Business Impact**: 
   - Detection Rate: 87.76%
   - Potential Savings: $10,510 (on test set)

## 👤 Author

Aakash Sethuraman
