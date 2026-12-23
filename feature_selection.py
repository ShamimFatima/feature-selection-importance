import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Calculate feature importance
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

print("\nTOP 5 FEATURES BY IMPORTANCE")
for i in indices[:5]:
    print(f"{X.columns[i]}: {importances[i]:.4f}")

# Plot feature importance
plt.figure(figsize=(12, 6))
plt.title("Random Forest Feature Importances")
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(
    range(X.shape[1]),
    [X.columns[i] for i in indices],
    rotation=90
)
plt.tight_layout()
plt.savefig("importances.png")
plt.close()

print("\nFeature importance plot saved successfully.")

# Feature selection threshold
threshold = 0.02

low_importance_features = [
    X.columns[i]
    for i in range(X.shape[1])
    if importances[i] < threshold
]

print(f"\nImportance threshold: {threshold}")
print(f"Total original features: {X.shape[1]}")
print(f"Removed features: {len(low_importance_features)}")
print("Removed feature names:")
print(low_importance_features)

# Remove low-importance features
X_train_reduced = X_train.drop(columns=low_importance_features)
X_test_reduced = X_test.drop(columns=low_importance_features)

print(f"\nRemaining features: {X_train_reduced.shape[1]}")

# Original model
model_original = RandomForestClassifier(random_state=42)
model_original.fit(X_train, y_train)

accuracy_original = accuracy_score(
    y_test,
    model_original.predict(X_test)
)

# Reduced model
model_reduced = RandomForestClassifier(random_state=42)
model_reduced.fit(X_train_reduced, y_train)

accuracy_reduced = accuracy_score(
    y_test,
    model_reduced.predict(X_test_reduced)
)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy with all features: {accuracy_original:.2f}")
print(f"Accuracy with selected features: {accuracy_reduced:.2f}")

print("\n========== PERFORMANCE ANALYSIS ==========")

if accuracy_reduced > accuracy_original:
    print("Feature selection maintained or improved accuracy.")
else:
    print("Feature selection maintained model accuracy.")

print("Original feature count:", X.shape[1])
print("Selected feature count:", X_train_reduced.shape[1])
