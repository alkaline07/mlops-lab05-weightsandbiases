"""
Wine Quality Classification using Random Forest and Gradient Boosting
Multi-class classification with Weights & Biases tracking
"""

import os
import numpy as np
import pandas as pd
import wandb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import urllib.request
import joblib

warnings.filterwarnings('ignore')

# Initialize wandb
wandb.login()

# Start a new wandb run
run = wandb.init(
    project="wine-quality-classification",
    name="ensemble-classifiers",
    tags=["random-forest", "gradient-boosting", "multiclass"],
    config={
        "dataset": "Wine Quality (Red Wine)",
        "test_size": 0.3,
        "random_state": 42,
        "n_estimators": 100,
        "max_depth": 10
    }
)

# Download the Wine Quality dataset from UCI
print("Downloading Wine Quality dataset...")
red_wine_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'
white_wine_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv'

# Download red wine data
if not os.path.exists('winequality-red.csv'):
    urllib.request.urlretrieve(red_wine_url, 'winequality-red.csv')
    print("Red wine dataset downloaded")

# Download white wine data
if not os.path.exists('winequality-white.csv'):
    urllib.request.urlretrieve(white_wine_url, 'winequality-white.csv')
    print("White wine dataset downloaded")

# Load the dataset (using red wine)
print("\nLoading dataset...")
data = pd.read_csv('winequality-red.csv', sep=';')

# Display dataset information
print(f"Dataset shape: {data.shape}")
print(f"Features: {list(data.columns)}")
print(f"\nQuality distribution:")
print(data['quality'].value_counts().sort_index())

# Prepare features and target
X = data.drop('quality', axis=1)
y = data['quality']

# Feature names for later use
feature_names = X.columns.tolist()

# Convert quality to categorical classes (0-indexed for consistency)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
quality_classes = label_encoder.classes_
num_classes = len(quality_classes)

print(f"\nNumber of classes: {num_classes}")
print(f"Quality classes: {quality_classes}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Log dataset statistics to wandb
wandb.log({
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "num_features": X.shape[1],
    "num_classes": num_classes
})

# ==================== Random Forest Classifier ====================
print("\n" + "="*60)
print("Training Random Forest Classifier...")
print("="*60)

# Initialize Random Forest
rf_params = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1
}

# Update wandb config
wandb.config.update({"rf_params": rf_params})

# Train Random Forest
rf_model = RandomForestClassifier(**rf_params)
rf_model.fit(X_train_scaled, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test_scaled)
rf_pred_proba = rf_model.predict_proba(X_test_scaled)

# Calculate metrics
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred, average='weighted')
rf_recall = recall_score(y_test, rf_pred, average='weighted')
rf_f1 = f1_score(y_test, rf_pred, average='weighted')

print(f"\nRandom Forest Performance:")
print(f"Accuracy: {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall: {rf_recall:.4f}")
print(f"F1-Score: {rf_f1:.4f}")

# Log Random Forest metrics to wandb
wandb.log({
    "rf_accuracy": rf_accuracy,
    "rf_precision": rf_precision,
    "rf_recall": rf_recall,
    "rf_f1_score": rf_f1
})

# ==================== Gradient Boosting Classifier ====================
print("\n" + "="*60)
print("Training Gradient Boosting Classifier...")
print("="*60)

# Initialize Gradient Boosting
gb_params = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'subsample': 0.8,
    'random_state': 42
}

# Update wandb config
wandb.config.update({"gb_params": gb_params})

# Train Gradient Boosting
gb_model = GradientBoostingClassifier(**gb_params)
gb_model.fit(X_train_scaled, y_train)

# Make predictions
gb_pred = gb_model.predict(X_test_scaled)
gb_pred_proba = gb_model.predict_proba(X_test_scaled)

# Calculate metrics
gb_accuracy = accuracy_score(y_test, gb_pred)
gb_precision = precision_score(y_test, gb_pred, average='weighted')
gb_recall = recall_score(y_test, gb_pred, average='weighted')
gb_f1 = f1_score(y_test, gb_pred, average='weighted')

print(f"\nGradient Boosting Performance:")
print(f"Accuracy: {gb_accuracy:.4f}")
print(f"Precision: {gb_precision:.4f}")
print(f"Recall: {gb_recall:.4f}")
print(f"F1-Score: {gb_f1:.4f}")

# Log Gradient Boosting metrics to wandb
wandb.log({
    "gb_accuracy": gb_accuracy,
    "gb_precision": gb_precision,
    "gb_recall": gb_recall,
    "gb_f1_score": gb_f1
})

# ==================== Model Comparison ====================
print("\n" + "="*60)
print("Model Comparison")
print("="*60)

comparison_data = {
    'Model': ['Random Forest', 'Gradient Boosting'],
    'Accuracy': [rf_accuracy, gb_accuracy],
    'Precision': [rf_precision, gb_precision],
    'Recall': [rf_recall, gb_recall],
    'F1-Score': [rf_f1, gb_f1]
}

comparison_df = pd.DataFrame(comparison_data)
print("\n", comparison_df.to_string(index=False))

# Determine best model
best_model_name = 'Random Forest' if rf_f1 > gb_f1 else 'Gradient Boosting'
best_model = rf_model if rf_f1 > gb_f1 else gb_model
best_pred = rf_pred if rf_f1 > gb_f1 else gb_pred

print(f"\nBest Model: {best_model_name}")

# Update wandb summary
run.summary.update({
    "best_model": best_model_name,
    "best_accuracy": max(rf_accuracy, gb_accuracy),
    "best_f1_score": max(rf_f1, gb_f1)
})

# ==================== Detailed Classification Report ====================
print("\n" + "="*60)
print(f"Classification Report - {best_model_name}")
print("="*60)

# Convert back to original labels
y_test_original = label_encoder.inverse_transform(y_test)
best_pred_original = label_encoder.inverse_transform(best_pred)

print(classification_report(
    y_test_original,
    best_pred_original,
    target_names=[f"Quality {q}" for q in quality_classes]
))

# ==================== Visualizations ====================
print("\nGenerating visualizations...")

# Close any existing plots to prevent display issues
plt.close('all')

# 1. Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Random Forest Confusion Matrix
rf_cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar_kws={'label': 'Count'})
axes[0].set_title('Random Forest - Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
axes[0].set_xticklabels([f'Q{q}' for q in quality_classes])
axes[0].set_yticklabels([f'Q{q}' for q in quality_classes])

# Gradient Boosting Confusion Matrix
gb_cm = confusion_matrix(y_test, gb_pred)
sns.heatmap(gb_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar_kws={'label': 'Count'})
axes[1].set_title('Gradient Boosting - Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')
axes[1].set_xticklabels([f'Q{q}' for q in quality_classes])
axes[1].set_yticklabels([f'Q{q}' for q in quality_classes])

plt.tight_layout()
wandb.log({"confusion_matrices": wandb.Image(fig)})
plt.savefig('confusion_matrices.png', dpi=100, bbox_inches='tight')
plt.close()

# 2. Feature Importance Comparison
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Random Forest Feature Importance
rf_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

axes[0].barh(rf_importance['feature'][:10], rf_importance['importance'][:10])
axes[0].set_xlabel('Importance')
axes[0].set_title('Random Forest - Top 10 Features')
axes[0].invert_yaxis()

# Gradient Boosting Feature Importance
gb_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

axes[1].barh(gb_importance['feature'][:10], gb_importance['importance'][:10])
axes[1].set_xlabel('Importance')
axes[1].set_title('Gradient Boosting - Top 10 Features')
axes[1].invert_yaxis()

plt.tight_layout()
wandb.log({"feature_importance": wandb.Image(fig)})
plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
plt.close()

# 3. Model Performance Comparison
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.35

rf_scores = [rf_accuracy, rf_precision, rf_recall, rf_f1]
gb_scores = [gb_accuracy, gb_precision, gb_recall, gb_f1]

bars1 = ax.bar(x - width/2, rf_scores, width, label='Random Forest', color='skyblue')
bars2 = ax.bar(x + width/2, gb_scores, width, label='Gradient Boosting', color='lightgreen')

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0, 1)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom')

plt.tight_layout()
wandb.log({"model_comparison": wandb.Image(fig)})
plt.savefig('model_comparison.png', dpi=100, bbox_inches='tight')
plt.close()

# 4. Quality Distribution - Actual vs Predicted
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Random Forest distributions
axes[0, 0].hist(y_test_original, bins=num_classes, alpha=0.7, label='Actual', edgecolor='black')
axes[0, 0].set_title('Random Forest - Actual Distribution')
axes[0, 0].set_xlabel('Quality Score')
axes[0, 0].set_ylabel('Count')

rf_pred_original = label_encoder.inverse_transform(rf_pred)
axes[0, 1].hist(rf_pred_original, bins=num_classes, alpha=0.7, color='skyblue', label='Predicted', edgecolor='black')
axes[0, 1].set_title('Random Forest - Predicted Distribution')
axes[0, 1].set_xlabel('Quality Score')
axes[0, 1].set_ylabel('Count')

# Gradient Boosting distributions
axes[1, 0].hist(y_test_original, bins=num_classes, alpha=0.7, label='Actual', edgecolor='black')
axes[1, 0].set_title('Gradient Boosting - Actual Distribution')
axes[1, 0].set_xlabel('Quality Score')
axes[1, 0].set_ylabel('Count')

gb_pred_original = label_encoder.inverse_transform(gb_pred)
axes[1, 1].hist(gb_pred_original, bins=num_classes, alpha=0.7, color='lightgreen', label='Predicted', edgecolor='black')
axes[1, 1].set_title('Gradient Boosting - Predicted Distribution')
axes[1, 1].set_xlabel('Quality Score')
axes[1, 1].set_ylabel('Count')

plt.tight_layout()
wandb.log({"quality_distributions": wandb.Image(fig)})
plt.savefig('quality_distributions.png', dpi=100, bbox_inches='tight')
plt.close()

print("✓ All visualizations saved and logged")

# Log confusion matrix using wandb sklearn integration
try:
    # Convert quality classes to list of strings for proper labeling
    quality_labels = [str(q) for q in sorted(np.unique(y_test_original))]
    wandb.sklearn.plot_confusion_matrix(
        y_test_original.astype(str),
        best_pred_original.astype(str),
        labels=quality_labels
    )
    print("✓ Confusion matrix logged to W&B")
except Exception as e:
    print(f"Note: Could not log confusion matrix to W&B: {e}")
    # Alternative: Log as a simple wandb table
    try:
        cm = confusion_matrix(y_test_original, best_pred_original)
        wandb.log({"final_confusion_matrix": wandb.plot.confusion_matrix(
            probs=None,
            y_true=y_test_original.tolist(),
            preds=best_pred_original.tolist(),
            class_names=[str(q) for q in quality_classes]
        )})
    except:
        pass

# ==================== Save Models ====================
print("\nSaving models...")

try:
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Save Random Forest model
    rf_model_path = os.path.join('models', 'wine_quality_rf_model.pkl')
    joblib.dump(rf_model, rf_model_path)
    print(f"✓ Random Forest model saved to {rf_model_path}")
    print(f"  File size: {os.path.getsize(rf_model_path) / 1024:.2f} KB")

    # Save Gradient Boosting model
    gb_model_path = os.path.join('models', 'wine_quality_gb_model.pkl')
    joblib.dump(gb_model, gb_model_path)
    print(f"✓ Gradient Boosting model saved to {gb_model_path}")
    print(f"  File size: {os.path.getsize(gb_model_path) / 1024:.2f} KB")

    # Save scaler
    scaler_path = os.path.join('models', 'wine_quality_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to {scaler_path}")
    print(f"  File size: {os.path.getsize(scaler_path) / 1024:.2f} KB")

    # Save label encoder
    label_encoder_path = os.path.join('models', 'wine_quality_label_encoder.pkl')
    joblib.dump(label_encoder, label_encoder_path)
    print(f"✓ Label encoder saved to {label_encoder_path}")
    print(f"  File size: {os.path.getsize(label_encoder_path) / 1024:.2f} KB")

    # Verify files were created
    print(f"\nVerifying saved files:")
    for file in [rf_model_path, gb_model_path, scaler_path, label_encoder_path]:
        if os.path.exists(file):
            print(f"  ✓ {file} exists")
        else:
            print(f"  ✗ {file} NOT FOUND")

    # Log models as artifacts to wandb
    try:
        artifact = wandb.Artifact('wine-quality-models', type='model')
        artifact.add_file(rf_model_path)
        artifact.add_file(gb_model_path)
        artifact.add_file(scaler_path)
        artifact.add_file(label_encoder_path)
        run.log_artifact(artifact)
        print("\n✓ Models logged to Weights & Biases")
    except Exception as e:
        print(f"\n✗ Could not log to W&B: {e}")

except Exception as e:
    print(f"\n✗ Error saving models: {e}")
    print(f"  Current directory: {os.getcwd()}")
    print(f"  Directory contents: {os.listdir('.')}")

# Test loading the saved models
print("\nTesting model loading...")
try:
    loaded_rf = joblib.load(rf_model_path)
    loaded_gb = joblib.load(gb_model_path)
    loaded_scaler = joblib.load(scaler_path)
    loaded_encoder = joblib.load(label_encoder_path)
    print("✓ All models loaded successfully!")

    # Make a test prediction to verify
    test_sample = X_test_scaled[:1]
    rf_test_pred = loaded_rf.predict(test_sample)
    gb_test_pred = loaded_gb.predict(test_sample)
    print(f"  Test prediction (RF): Quality {loaded_encoder.inverse_transform(rf_test_pred)[0]}")
    print(f"  Test prediction (GB): Quality {loaded_encoder.inverse_transform(gb_test_pred)[0]}")

except Exception as e:
    print(f"✗ Error loading models: {e}")

# ==================== Training Complete ====================
print("\n" + "="*60)
print("Training Complete!")
print("="*60)
print(f"View run at: {run.url}")

# Finish the wandb run
run.finish()