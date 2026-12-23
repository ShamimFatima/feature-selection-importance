# Feature Selection & Importance

## Overview
Feature selection using Random Forest and the Breast Cancer Wisconsin dataset.

## Objectives
- Understand feature importance.
- Rank features using Random Forest.
- Remove low-importance features.
- Compare original and reduced model performance.

## Dataset
- Breast Cancer Wisconsin dataset
- 569 samples
- 30 features
- Binary classification

## Technologies
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Methodology
1. Load the dataset.
2. Split into training and testing sets.
3. Train a Random Forest classifier.
4. Calculate feature importance.
5. Remove features below 0.02 importance.
6. Compare original and reduced model accuracy.

## Installation
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Execution
    python feature_selection.py

## Output
- Feature importance rankings.
- Removed low-importance features.
- Model accuracy comparison.
- importances.png visualization.

## Author
Shamim Fatima
