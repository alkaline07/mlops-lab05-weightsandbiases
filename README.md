# Wine Quality Classification with Ensemble Methods

Multi-class classification project using Random Forest and Gradient Boosting to predict wine quality scores based on physicochemical properties, with Weights & Biases for experiment tracking.

## Dataset

- **Source**: UCI Machine Learning Repository - Wine Quality Dataset
- **Features**: 11 physicochemical properties (acidity, sugar, pH, alcohol, etc.)
- **Target**: Wine quality score (3-9)
- **Samples**: Red wine (1,599) and White wine (4,898)

## Requirements

Create a `requirements.txt` file with:

```txt
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
wandb>=0.12.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.0.0
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd wine-quality-classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Login to Weights & Biases
wandb login
```

## Usage

Run the training script:

```bash
python wine_quality_ensemble.py
```

The script will:
1. Download the wine quality dataset automatically
2. Train Random Forest and Gradient Boosting classifiers
3. Compare both models and select the best performer
4. Log metrics and visualizations to Weights & Biases
5. Save the trained models to `.pkl` files



## Model Performance

Expected performance on red wine dataset:
- **Random Forest Accuracy**: ~67-72%
- **Gradient Boosting Accuracy**: ~65-70%
- **F1-Score**: ~0.65-0.70
- **Classes**: 6 (quality scores 3-8)

## Key Features

- Multi-class classification using Random Forest and Gradient Boosting
- Model comparison to select best performer
- Automatic dataset download from UCI repository
- Comprehensive metrics (accuracy, precision, recall, F1-score)
- Dual confusion matrix visualization
- Feature importance analysis for both models
- Model performance comparison charts
- Standardized feature scaling
- Model persistence using joblib

## Weights & Biases Integration

View your experiment results at: `https://wandb.ai/YOUR_USERNAME/wine-quality-classification`

Tracked metrics include:
- Training/validation error rates
- Classification metrics
- Confusion matrix
- Feature importance plots
- Learning curves

## Customization

Modify model parameters in the script:

```python
# Random Forest parameters
rf_params = {
    'n_estimators': 100,      # Number of trees
    'max_depth': 10,          # Tree depth
    'min_samples_split': 5,   # Min samples to split
    'max_features': 'sqrt',   # Features per split
}

# Gradient Boosting parameters
gb_params = {
    'n_estimators': 100,      # Number of boosting stages
    'learning_rate': 0.1,     # Learning rate
    'max_depth': 5,           # Tree depth
    'subsample': 0.8,         # Subsample ratio
}
```

## License

MIT