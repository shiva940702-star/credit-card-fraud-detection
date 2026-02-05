# ============================================================================
# CREDIT CARD FRAUD DETECTION SYSTEM
# Author: Aakash Sethuraman
# Dataset: 284,807 Credit Card Transactions
# Goal: Detect fraudulent transactions with high accuracy
# ============================================================================

import sys
import io

# Fix Windows console encoding for Unicode
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
import xgboost as xgb
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS_DIR = os.path.join(BASE_DIR, 'visualizations')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

def print_header(title):
    """Print formatted section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ============================================================================
# CELL 1: LOAD DATASET
# ============================================================================
print_header("LOADING CREDIT CARD FRAUD DATASET")

df = pd.read_csv(os.path.join(BASE_DIR, 'creditcard.csv'))

print(f"\n✅ Dataset loaded successfully!")
print(f"   📊 Total Transactions: {len(df):,}")
print(f"   📊 Total Features: {df.shape[1]-1}")
print(f"   📊 Dataset Size: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")


# ============================================================================
# CELL 2: DATA EXPLORATION
# ============================================================================
print_header("DATA EXPLORATION")

print(f"\n📋 Dataset Information:")
print(f"   ▪ Shape: {df.shape}")
print(f"   ▪ Columns: {df.shape[1]}")
print(f"   ▪ Rows: {df.shape[0]:,}")

# Check missing values
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   ✅ No missing values found!")
else:
    print(f"   ⚠️ Missing values: {missing[missing > 0].to_dict()}")

# Check duplicates
duplicates = df.duplicated().sum()
print(f"\n📋 Duplicate Rows: {duplicates:,}")


# ============================================================================
# CELL 3: FRAUD VS NORMAL ANALYSIS
# ============================================================================
print_header("FRAUD VS NORMAL TRANSACTION ANALYSIS")

fraud_count = (df['Class'] == 1).sum()
normal_count = (df['Class'] == 0).sum()
fraud_percentage = fraud_count / len(df) * 100

print(f"\n📊 Transaction Distribution:")
print(f"   ▪ Normal Transactions:     {normal_count:,} ({100-fraud_percentage:.2f}%)")
print(f"   ▪ Fraudulent Transactions: {fraud_count:,} ({fraud_percentage:.3f}%)")
print(f"   ▪ Fraud Ratio: 1 fraud per {int(normal_count/fraud_count)} transactions")

print(f"\n⚠️ CLASS IMBALANCE DETECTED!")
print(f"   Dataset is highly imbalanced: {normal_count/fraud_count:.0f}:1 ratio")

# Amount statistics
print(f"\n💰 TRANSACTION AMOUNT ANALYSIS:")
print(f"\nNormal Transactions:")
print(f"   ▪ Average: ${df[df['Class']==0]['Amount'].mean():.2f}")
print(f"   ▪ Median:  ${df[df['Class']==0]['Amount'].median():.2f}")
print(f"   ▪ Max:     ${df[df['Class']==0]['Amount'].max():.2f}")

print(f"\nFraudulent Transactions:")
print(f"   ▪ Average: ${df[df['Class']==1]['Amount'].mean():.2f}")
print(f"   ▪ Median:  ${df[df['Class']==1]['Amount'].median():.2f}")
print(f"   ▪ Max:     ${df[df['Class']==1]['Amount'].max():.2f}")


# ============================================================================
# CELL 4: VISUALIZATIONS - FRAUD ANALYSIS
# ============================================================================
print_header("CREATING VISUALIZATIONS")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('CREDIT CARD FRAUD DETECTION - EXPLORATORY ANALYSIS', 
             fontsize=16, fontweight='bold', y=0.995)

# 1. Class Distribution (Pie)
ax1 = axes[0, 0]
class_counts = df['Class'].value_counts()
colors = ['#27ae60', '#e74c3c']
wedges, texts, autotexts = ax1.pie(class_counts, 
                                     labels=['Normal', 'Fraud'],
                                     autopct='%1.2f%%',
                                     colors=colors,
                                     startangle=90,
                                     explode=(0, 0.1))
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)
ax1.set_title(f'Class Distribution\n(Fraud: {fraud_count:,} / {fraud_percentage:.3f}%)', 
              fontsize=12, fontweight='bold')

# 2. Transaction Amount Distribution
ax2 = axes[0, 1]
ax2.hist(df[df['Class']==0]['Amount'], bins=50, alpha=0.7, 
         label='Normal', color='#27ae60', edgecolor='black')
ax2.hist(df[df['Class']==1]['Amount'], bins=50, alpha=0.7, 
         label='Fraud', color='#e74c3c', edgecolor='black')
ax2.set_xlabel('Transaction Amount ($)')
ax2.set_ylabel('Frequency')
ax2.set_title('Transaction Amount Distribution', fontsize=12, fontweight='bold')
ax2.legend()
ax2.set_xlim(0, 500)

# 3. Class Count Bar
ax3 = axes[0, 2]
bars = ax3.bar(['Normal', 'Fraud'], [normal_count, fraud_count], 
               color=['#27ae60', '#e74c3c'], edgecolor='black')
ax3.set_ylabel('Count')
ax3.set_title('Class Count', fontsize=12, fontweight='bold')
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4. Amount Boxplot
ax4 = axes[1, 0]
df_box = df[df['Amount'] < 500]
ax4.boxplot([df_box[df_box['Class']==0]['Amount'], 
             df_box[df_box['Class']==1]['Amount']], 
            labels=['Normal', 'Fraud'])
ax4.set_ylabel('Amount ($)')
ax4.set_title('Amount Distribution by Class', fontsize=12, fontweight='bold')

# 5. Time Distribution
ax5 = axes[1, 1]
ax5.hist(df[df['Class']==0]['Time']/3600, bins=48, alpha=0.7, 
         label='Normal', color='#27ae60')
ax5.hist(df[df['Class']==1]['Time']/3600, bins=48, alpha=0.7, 
         label='Fraud', color='#e74c3c')
ax5.set_xlabel('Time (Hours)')
ax5.set_ylabel('Frequency')
ax5.set_title('Transaction Time Distribution', fontsize=12, fontweight='bold')
ax5.legend()

# 6. Correlation with Target
ax6 = axes[1, 2]
correlations = df.corr()['Class'].drop('Class').sort_values()
top_corr = pd.concat([correlations.head(5), correlations.tail(5)])
colors_corr = ['#e74c3c' if x < 0 else '#27ae60' for x in top_corr]
ax6.barh(top_corr.index, top_corr.values, color=colors_corr)
ax6.set_xlabel('Correlation with Fraud')
ax6.set_title('Top Feature Correlations', fontsize=12, fontweight='bold')
ax6.axvline(x=0, color='black', linestyle='-', linewidth=0.5)

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'eda_overview.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: visualizations/eda_overview.png")


# ============================================================================
# CELL 5: DATA PREPROCESSING
# ============================================================================
print_header("DATA PREPROCESSING")

# Scale Amount
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))

# Create Hour feature
df['Hour'] = (df['Time'] / 3600) % 24

# Prepare features and target
X = df.drop(['Class', 'Time', 'Amount'], axis=1)
y = df['Class']

print(f"✅ Features prepared: {X.shape[1]} features")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Train set: {len(X_train):,} samples")
print(f"✅ Test set: {len(X_test):,} samples")

# Apply SMOTE
print("\n🔄 Applying SMOTE to handle class imbalance...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"✅ After SMOTE:")
print(f"   Normal: {(y_train_balanced == 0).sum():,}")
print(f"   Fraud:  {(y_train_balanced == 1).sum():,}")


# ============================================================================
# CELL 6: MODEL 1 - LOGISTIC REGRESSION
# ============================================================================
print_header("MODEL 1: LOGISTIC REGRESSION (BASELINE)")

print("\n🔄 Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_balanced, y_train_balanced)

lr_pred = lr_model.predict(X_test)
lr_pred_proba = lr_model.predict_proba(X_test)[:, 1]

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)
lr_roc_auc = roc_auc_score(y_test, lr_pred_proba)

print(f"\n📊 LOGISTIC REGRESSION RESULTS:")
print(f"   ▪ Accuracy:  {lr_accuracy*100:.2f}%")
print(f"   ▪ Precision: {lr_precision*100:.2f}%")
print(f"   ▪ Recall:    {lr_recall*100:.2f}%")
print(f"   ▪ F1-Score:  {lr_f1*100:.2f}%")
print(f"   ▪ ROC-AUC:   {lr_roc_auc:.4f}")

cm_lr = confusion_matrix(y_test, lr_pred)
print(f"\n📋 Confusion Matrix:")
print(f"   True Negatives:  {cm_lr[0,0]:,}")
print(f"   False Positives: {cm_lr[0,1]:,}")
print(f"   False Negatives: {cm_lr[1,0]:,}")
print(f"   True Positives:  {cm_lr[1,1]:,}")


# ============================================================================
# CELL 7: MODEL 2 - RANDOM FOREST
# ============================================================================
print_header("MODEL 2: RANDOM FOREST CLASSIFIER")

print("\n🔄 Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)
rf_model.fit(X_train_balanced, y_train_balanced)

rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_roc_auc = roc_auc_score(y_test, rf_pred_proba)

print(f"\n📊 RANDOM FOREST RESULTS:")
print(f"   ▪ Accuracy:  {rf_accuracy*100:.2f}%")
print(f"   ▪ Precision: {rf_precision*100:.2f}%")
print(f"   ▪ Recall:    {rf_recall*100:.2f}%")
print(f"   ▪ F1-Score:  {rf_f1*100:.2f}%")
print(f"   ▪ ROC-AUC:   {rf_roc_auc:.4f}")

cm_rf = confusion_matrix(y_test, rf_pred)
print(f"\n📋 Confusion Matrix:")
print(f"   True Negatives:  {cm_rf[0,0]:,}")
print(f"   False Positives: {cm_rf[0,1]:,}")
print(f"   False Negatives: {cm_rf[1,0]:,}")
print(f"   True Positives:  {cm_rf[1,1]:,}")


# ============================================================================
# CELL 8: MODEL 3 - XGBOOST
# ============================================================================
print_header("MODEL 3: XGBOOST CLASSIFIER")

print("\n🔄 Training XGBoost...")
scale_pos_weight = (y_train_balanced == 0).sum() / (y_train_balanced == 1).sum()

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric='logloss'
)
xgb_model.fit(X_train_balanced, y_train_balanced)

xgb_pred = xgb_model.predict(X_test)
xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_precision = precision_score(y_test, xgb_pred)
xgb_recall = recall_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred)
xgb_roc_auc = roc_auc_score(y_test, xgb_pred_proba)

print(f"\n📊 XGBOOST RESULTS:")
print(f"   ▪ Accuracy:  {xgb_accuracy*100:.2f}%")
print(f"   ▪ Precision: {xgb_precision*100:.2f}%")
print(f"   ▪ Recall:    {xgb_recall*100:.2f}%")
print(f"   ▪ F1-Score:  {xgb_f1*100:.2f}%")
print(f"   ▪ ROC-AUC:   {xgb_roc_auc:.4f}")

cm_xgb = confusion_matrix(y_test, xgb_pred)
print(f"\n📋 Confusion Matrix:")
print(f"   True Negatives:  {cm_xgb[0,0]:,}")
print(f"   False Positives: {cm_xgb[0,1]:,}")
print(f"   False Negatives: {cm_xgb[1,0]:,}")
print(f"   True Positives:  {cm_xgb[1,1]:,}")


# ============================================================================
# CELL 9: MODEL COMPARISON
# ============================================================================
print_header("MODEL COMPARISON")

models_comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost'],
    'Accuracy': [lr_accuracy, rf_accuracy, xgb_accuracy],
    'Precision': [lr_precision, rf_precision, xgb_precision],
    'Recall': [lr_recall, rf_recall, xgb_recall],
    'F1-Score': [lr_f1, rf_f1, xgb_f1],
    'ROC-AUC': [lr_roc_auc, rf_roc_auc, xgb_roc_auc]
})

for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
    models_comparison[col] = (models_comparison[col] * 100).round(2)

print("\n📊 MODEL PERFORMANCE COMPARISON:")
print(models_comparison.to_string(index=False))

best_f1_idx = models_comparison['F1-Score'].idxmax()
best_model_name = models_comparison.loc[best_f1_idx, 'Model']
best_f1_score = models_comparison.loc[best_f1_idx, 'F1-Score']

print(f"\n🏆 BEST MODEL (by F1-Score): {best_model_name}")
print(f"   F1-Score: {best_f1_score:.2f}%")

# Visualization: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('MODEL PERFORMANCE COMPARISON', fontsize=16, fontweight='bold')

ax1 = axes[0]
x = np.arange(len(models_comparison))
width = 0.15
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']

for i, metric in enumerate(metrics):
    ax1.bar(x + i*width, models_comparison[metric], width, 
            label=metric, color=colors[i], edgecolor='black')

ax1.set_xlabel('Models', fontsize=11)
ax1.set_ylabel('Score (%)', fontsize=11)
ax1.set_title('All Metrics Comparison', fontsize=13, fontweight='bold')
ax1.set_xticks(x + width * 2)
ax1.set_xticklabels(models_comparison['Model'], fontsize=10)
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, 105)

ax2 = axes[1]
bars = ax2.bar(models_comparison['Model'], models_comparison['F1-Score'], 
               color=['#3498db', '#2ecc71', '#e67e22'], edgecolor='black')
ax2.set_ylabel('F1-Score (%)', fontsize=11)
ax2.set_title('F1-Score Comparison', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_ylim(0, 100)

for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: visualizations/model_comparison.png")


# ============================================================================
# CELL 10: CONFUSION MATRIX VISUALIZATION
# ============================================================================
print_header("CONFUSION MATRIX VISUALIZATION")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('CONFUSION MATRICES - ALL MODELS', fontsize=16, fontweight='bold')

cms = [cm_lr, cm_rf, cm_xgb]
names = ['Logistic Regression', 'Random Forest', 'XGBoost']

for ax, cm, name in zip(axes, cms, names):
    sns.heatmap(cm, annot=True, fmt=',', cmap='Blues', ax=ax,
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'],
                annot_kws={'size': 14})
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title(name, fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: visualizations/confusion_matrices.png")


# ============================================================================
# CELL 11: ROC CURVES
# ============================================================================
print_header("ROC CURVE COMPARISON")

fig, ax = plt.subplots(figsize=(10, 8))

# Calculate ROC curves
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_pred_proba)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_pred_proba)
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_pred_proba)

ax.plot(lr_fpr, lr_tpr, label=f'Logistic Regression (AUC = {lr_roc_auc:.4f})', 
        color='#3498db', linewidth=2)
ax.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {rf_roc_auc:.4f})', 
        color='#2ecc71', linewidth=2)
ax.plot(xgb_fpr, xgb_tpr, label=f'XGBoost (AUC = {xgb_roc_auc:.4f})', 
        color='#e67e22', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)

ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC CURVE COMPARISON', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: visualizations/roc_curves.png")


# ============================================================================
# CELL 12: FEATURE IMPORTANCE
# ============================================================================
print_header("FEATURE IMPORTANCE ANALYSIS")

# Random Forest Feature Importance
rf_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

# XGBoost Feature Importance
xgb_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔝 TOP 10 FEATURES (Random Forest):")
print(rf_importance.head(10).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle('FEATURE IMPORTANCE ANALYSIS', fontsize=16, fontweight='bold')

# Random Forest
ax1 = axes[0]
top_rf = rf_importance.head(15).sort_values('Importance', ascending=True)
ax1.barh(top_rf['Feature'], top_rf['Importance'], color='#2ecc71', edgecolor='black')
ax1.set_xlabel('Importance')
ax1.set_title('Random Forest - Top 15 Features', fontsize=13, fontweight='bold')

# XGBoost
ax2 = axes[1]
top_xgb = xgb_importance.head(15).sort_values('Importance', ascending=True)
ax2.barh(top_xgb['Feature'], top_xgb['Importance'], color='#e67e22', edgecolor='black')
ax2.set_xlabel('Importance')
ax2.set_title('XGBoost - Top 15 Features', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(VIS_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: visualizations/feature_importance.png")


# ============================================================================
# CELL 13: BUSINESS IMPACT CALCULATION
# ============================================================================
print_header("BUSINESS IMPACT ANALYSIS")

# Use XGBoost (typically best performer)
avg_fraud_amount = df[df['Class'] == 1]['Amount'].mean()
total_fraud_test = (y_test == 1).sum()
detected_fraud = cm_xgb[1, 1]
missed_fraud = cm_xgb[1, 0]

print(f"\n💰 BUSINESS IMPACT (XGBoost Model):")
print(f"\n   Average Fraud Transaction: ${avg_fraud_amount:.2f}")
print(f"   Total Frauds in Test Set: {total_fraud_test}")
print(f"   Frauds Detected (TP): {detected_fraud}")
print(f"   Frauds Missed (FN): {missed_fraud}")

potential_savings = detected_fraud * avg_fraud_amount
potential_loss = missed_fraud * avg_fraud_amount

print(f"\n   💵 Potential Savings: ${potential_savings:,.2f}")
print(f"   ⚠️ Potential Loss: ${potential_loss:,.2f}")
print(f"   📊 Detection Rate: {detected_fraud/total_fraud_test*100:.2f}%")


# ============================================================================
# CELL 14: SAVE MODELS
# ============================================================================
print_header("SAVING MODELS")

# Save models
joblib.dump(lr_model, os.path.join(MODEL_DIR, 'logistic_regression.pkl'))
joblib.dump(rf_model, os.path.join(MODEL_DIR, 'random_forest.pkl'))
joblib.dump(xgb_model, os.path.join(MODEL_DIR, 'xgboost.pkl'))
joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

print("✅ Saved: models/logistic_regression.pkl")
print("✅ Saved: models/random_forest.pkl")
print("✅ Saved: models/xgboost.pkl")
print("✅ Saved: models/scaler.pkl")


# ============================================================================
# FINAL SUMMARY
# ============================================================================
print_header("PROJECT COMPLETE")

print("""
╔══════════════════════════════════════════════════════════════════════╗
║              CREDIT CARD FRAUD DETECTION - SUMMARY                   ║
╠══════════════════════════════════════════════════════════════════════╣
║  Dataset: 284,807 transactions (492 frauds, 0.17%)                   ║
║  Models Trained: Logistic Regression, Random Forest, XGBoost         ║
║  Technique: SMOTE for class imbalance                                ║
╠══════════════════════════════════════════════════════════════════════╣
║  OUTPUT FILES:                                                       ║
║  📊 visualizations/eda_overview.png                                  ║
║  📊 visualizations/model_comparison.png                              ║
║  📊 visualizations/confusion_matrices.png                            ║
║  📊 visualizations/roc_curves.png                                    ║
║  📊 visualizations/feature_importance.png                            ║
║  🤖 models/logistic_regression.pkl                                   ║
║  🤖 models/random_forest.pkl                                         ║
║  🤖 models/xgboost.pkl                                               ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print(f"🏆 Best Model: {best_model_name} (F1-Score: {best_f1_score:.2f}%)")
print("\n✅ Project completed successfully!")
